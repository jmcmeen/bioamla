"""Prediction with a multi-label AST model: every label at or above a threshold, or none."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def multi_label_ast(tmp_path_factory) -> Path:
    """A tiny random AST saved as a multi-label model, whose classifier biases put class
    "a" far above and class "c" far below any threshold."""
    torch.manual_seed(0)
    config = transformers.ASTConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
        num_mel_bins=128, max_length=128, num_labels=3,
        id2label={0: "a", 1: "b", 2: "c"}, label2id={"a": 0, "b": 1, "c": 2},
        problem_type="multi_label_classification",
    )  # fmt: skip
    model = transformers.ASTForAudioClassification(config)
    with torch.no_grad():
        model.classifier.dense.weight.zero_()
        model.classifier.dense.bias.copy_(torch.tensor([6.0, 0.0, -6.0]))  # 0.998, 0.5, 0.002
    path = tmp_path_factory.mktemp("multi-label-ast")
    model.save_pretrained(path)
    transformers.ASTFeatureExtractor(num_mel_bins=128, max_length=128).save_pretrained(path)
    return path


@pytest.fixture
def clip(tmp_path) -> str:
    import soundfile as sf

    path = tmp_path / "clip.wav"
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
    return str(path)


def test_labels_at_or_above_the_threshold(multi_label_ast, clip) -> None:
    from bioamla.ml.inference import ASTInference

    inference = ASTInference(str(multi_label_ast), device="cpu", threshold=0.4)
    assert inference.multi_label
    result = inference.predict(clip)
    assert result.predicted_label == "a;b"  # best first; c is far below
    assert result.confidence == pytest.approx(0.9975, abs=1e-3)
    labels = result.ranked()["labels"]
    assert [entry["label"] for entry in labels] == ["a", "b"]


def test_nothing_above_the_threshold_is_an_empty_prediction(multi_label_ast, clip) -> None:
    from bioamla.ml.inference import ASTInference

    result = ASTInference(str(multi_label_ast), device="cpu", threshold=0.999).predict(clip)
    assert result.predicted_label == ""
    assert result.ranked()["labels"] == []


def test_a_single_label_model_is_unchanged(tiny_ast, clip) -> None:
    from bioamla.ml.inference import ASTInference

    inference = ASTInference(str(tiny_ast), device="cpu")
    assert not inference.multi_label
    result = inference.predict(clip)
    assert result.predicted_label in {"a", "b"} and result.detected is None
    assert "labels" not in result.ranked()


def test_the_threshold_must_be_a_score(multi_label_ast) -> None:
    from bioamla.exceptions import InvalidInputError
    from bioamla.ml.inference import ASTInference

    with pytest.raises(InvalidInputError, match="between 0 and 1"):
        ASTInference(str(multi_label_ast), device="cpu", threshold=1.5)


def test_a_score_exactly_at_the_threshold_is_detected(multi_label_ast, clip) -> None:
    from bioamla.ml.inference import ASTInference

    # Class "b" has a zero logit, so its score is exactly 0.5.
    result = ASTInference(str(multi_label_ast), device="cpu", threshold=0.5).predict(clip)
    assert result.predicted_label == "a;b"


def test_a_multi_label_prediction_has_no_margin(multi_label_ast, clip) -> None:
    from bioamla.ml.inference import ASTInference

    result = ASTInference(str(multi_label_ast), device="cpu").predict(clip, top_k=3)
    assert result.top_k_scores is not None and len(result.top_k_scores) == 3
    assert result.margin is None
    assert result.ranked()["margin"] is None


@pytest.fixture
def soundscape(tmp_path) -> tuple[Path, Path]:
    """Three clips and their list ground truth: "a", "a" and "b", none (plus a label the
    model doesn't know)."""
    import soundfile as sf

    folder = tmp_path / "clips"
    folder.mkdir()
    for name in ("x.wav", "y.wav", "z.wav"):
        sf.write(folder / name, np.zeros(16000, dtype=np.float32), 16000)
    truth = tmp_path / "metadata.csv"
    truth.write_text("file_name,labels\nx.wav,a\ny.wav,a;b\nz.wav,zzz\n")
    return folder, truth


def test_a_multi_label_model_is_scored_against_lists(multi_label_ast, soundscape) -> None:
    from bioamla.ml.ast_service import evaluate_directory

    folder, truth = soundscape
    # The model scores every clip a 0.998, b exactly 0.5, c 0.002.
    result = evaluate_directory(str(folder), str(multi_label_ast), str(truth))
    assert result.multi_label and result.threshold == 0.5
    assert result.cmap == pytest.approx(0.5)  # AP(a) = 2/3, AP(b) = 1/3 (tied scores)
    assert result.auroc == pytest.approx(0.5)
    assert result.accuracy == pytest.approx(1 / 3)  # only y's whole set (a;b) is right
    assert result.f1_score == pytest.approx((0.8 + 0.5) / 2)  # c neither occurs nor is predicted
    assert set(result.per_class) == {"a", "b"}
    assert result.per_class["a"]["average_precision"] == pytest.approx(2 / 3)
    assert result.per_class["a"]["support"] == 2
    assert result.unknown_labels == ["zzz"]
    assert result.confusion_matrix is None


def test_the_threshold_changes_what_counts_as_predicted(multi_label_ast, soundscape) -> None:
    from bioamla.exceptions import InvalidInputError
    from bioamla.ml.ast_service import evaluate_directory

    folder, truth = soundscape
    result = evaluate_directory(str(folder), str(multi_label_ast), str(truth), threshold=0.6)
    assert result.accuracy == pytest.approx(1 / 3)  # x: just a, now right; y: b missed
    assert result.cmap == pytest.approx(0.5)  # ranking doesn't depend on it
    with pytest.raises(InvalidInputError, match="between 0 and 1"):
        evaluate_directory(str(folder), str(multi_label_ast), str(truth), threshold=1.0)


def test_list_ground_truth_needs_a_multi_label_model(tiny_ast, soundscape, tmp_path) -> None:
    from bioamla.exceptions import InvalidInputError
    from bioamla.ml.ast_service import evaluate_directory

    folder, truth = soundscape
    with pytest.raises(InvalidInputError, match="single-label model"):
        evaluate_directory(str(folder), str(tiny_ast), str(truth))
    # A labels column named explicitly holds one label per file, as in training.
    single = tmp_path / "single.csv"
    single.write_text("file_name,labels\nx.wav,a\ny.wav,b\nz.wav,a\n")
    result = evaluate_directory(str(folder), str(tiny_ast), str(single), label_column="labels")
    assert result.total_samples == 3 and not result.multi_label
    # The multi-label threshold doesn't apply to a single-label model.
    evaluate_directory(str(folder), str(tiny_ast), str(single), label_column="labels",
                       threshold=1.0)  # fmt: skip


def test_ground_truth_with_none_of_the_models_classes_is_refused(
    multi_label_ast, soundscape, tmp_path
) -> None:
    from bioamla.exceptions import InvalidInputError
    from bioamla.ml.ast_service import evaluate_directory

    folder, _ = soundscape
    commas = tmp_path / "commas.csv"
    commas.write_text('file_name,labels\nx.wav,"a,b"\ny.wav,\nz.wav,A\n')
    with pytest.raises(InvalidInputError, match="None of the ground truth's labels"):
        evaluate_directory(str(folder), str(multi_label_ast), str(commas))


def test_scores_that_vary_by_file_are_ranked_per_class() -> None:
    from bioamla.ml.ast_service import _multi_label_result

    # Class a: the two files holding it score highest (AP 1); class b: the file holding
    # it scores lowest of three (AP 1/3).
    logits = [[3.0, 2.0], [2.0, -1.0], [-3.0, 0.5]]
    result = _multi_label_result(["a", "a;b", ""], logits, {0: "a", 1: "b"}, 0.5, [])
    assert result.per_class["a"]["average_precision"] == pytest.approx(1.0)
    assert result.per_class["b"]["average_precision"] == pytest.approx(1 / 3)
    assert result.cmap == pytest.approx((1 + 1 / 3) / 2)
    # At 0.5 (logit 0): a on rows 0-1 (both right), b on rows 0 and 2 (both wrong),
    # so no row's whole label set is right.
    assert result.per_class["a"]["precision"] == pytest.approx(1.0)
    assert result.per_class["b"]["precision"] == pytest.approx(0.0)
    assert result.accuracy == pytest.approx(0.0)


def test_the_reports_show_multi_label_measures(multi_label_ast, soundscape) -> None:
    from bioamla.ml import evaluation_csv_rows, evaluation_text
    from bioamla.ml.ast_service import evaluate_directory

    folder, truth = soundscape
    result = evaluate_directory(str(folder), str(multi_label_ast), str(truth))
    text = evaluation_text(result)
    assert "cmap: 0.5" in text and "unknown_labels: zzz" in text and "  ap" in text
    rows = evaluation_csv_rows(result)
    assert rows[0]["average_precision"] == pytest.approx(0.5)
    assert {r["label"] for r in rows[1:]} == {"a", "b"}


def test_the_cli_evaluates_a_multi_label_model(multi_label_ast, soundscape) -> None:
    from click.testing import CliRunner

    from bioamla.cli.cli import cli

    folder, truth = soundscape
    result = CliRunner().invoke(
        cli,
        ["models", "ast", "evaluate", str(folder), "--model-path", str(multi_label_ast),
         "-g", str(truth), "--threshold", "0.4"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "cmAP" in result.output and "0.5000" in result.output
    assert "Threshold" in result.output and "zzz" in result.output


def test_the_cli_prints_none_for_an_empty_prediction(multi_label_ast, clip) -> None:
    from click.testing import CliRunner

    from bioamla.cli.cli import cli

    result = CliRunner().invoke(
        cli,
        ["models", "ast", "predict", clip, "--model-path", str(multi_label_ast),
         "--threshold", "0.999"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "(none)" in result.output


def test_the_argmax_helpers_refuse_a_multi_label_model(multi_label_ast) -> None:
    from bioamla.exceptions import InvalidInputError
    from bioamla.ml.ast import ast_predict, ast_predict_batch

    model = transformers.ASTForAudioClassification.from_pretrained(multi_label_ast)
    features = torch.zeros(1, 128, 128)
    for predict in (ast_predict, ast_predict_batch):
        with pytest.raises(InvalidInputError, match="multi-label"):
            predict(features, model)
