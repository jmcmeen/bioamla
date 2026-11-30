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
