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


def test_evaluation_refuses_a_multi_label_model(multi_label_ast, clip, tmp_path) -> None:
    from bioamla.exceptions import InvalidInputError
    from bioamla.ml.ast_service import evaluate_directory

    truth = tmp_path / "truth.csv"
    truth.write_text("file_name,label\nclip.wav,a\n")
    with pytest.raises(InvalidInputError, match="multi-label"):
        evaluate_directory(str(Path(clip).parent), str(multi_label_ast), str(truth))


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
