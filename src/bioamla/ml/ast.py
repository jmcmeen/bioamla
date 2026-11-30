"""
Audio Spectrogram Transformer (AST) — load, predict, feature extraction.
========================================================================

Low-level building blocks for using Audio Spectrogram Transformer models
(HuggingFace ``transformers``) for audio classification: model loading,
single-clip and batched prediction, feature extraction, and whole-file
prediction. Segmented / multi-file inference lives in
:class:`bioamla.ml.inference.ASTInference` and the ``bioamla.ml.batch`` wrappers.

PyTorch / transformers ship in the base install but are imported lazily inside
each function so this module imports fast. Model-load / inference failures raise
:class:`~bioamla.exceptions.ModelError`.

Performance features:
- Cached feature extractor (avoids recreation per call)
- Half-precision (FP16) model loading
- ``torch.compile()`` for optimized model execution
"""

import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from bioamla.common.config import config_dataclass
from bioamla.exceptions import InvalidInputError, ModelError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np
    import torch
    from transformers import ASTFeatureExtractor, AutoModelForAudioClassification


def _require_torch():
    """Import and return the torch module."""
    import torch

    return torch


def _require_transformers():
    """Import and return AST transformers symbols."""
    from transformers import ASTFeatureExtractor, AutoModelForAudioClassification

    return ASTFeatureExtractor, AutoModelForAudioClassification


def _torchaudio_helpers():
    """Lazily import the torchaudio waveform helpers."""
    from bioamla.audio.torchaudio import (
        load_waveform_tensor,
        resample_waveform_tensor,
        split_waveform_tensor,
    )

    return load_waveform_tensor, resample_waveform_tensor, split_waveform_tensor


@config_dataclass
class InferenceConfig:
    """Configuration for optimized batch inference."""

    batch_size: int = 8
    use_fp16: bool = False
    use_compile: bool = False
    num_workers: int = 1


def load_feature_extractor(model_path: str | None = None) -> "ASTFeatureExtractor":
    """The feature extractor saved with ``model_path``: its feature settings and the
    training set's mean and std.

    Without a model, or when the model has no ``preprocessor_config.json`` (a model
    trained before bioamla saved one), this is the default :class:`ASTFeatureExtractor`,
    with a warning: audio is then prepared with AudioSet's statistics, not the
    model's, and its predictions may be off.

    Args:
        model_path: A local model folder or Hugging Face ID.
    """
    ASTFeatureExtractor, _ = _require_transformers()
    if model_path:
        try:
            return ASTFeatureExtractor.from_pretrained(model_path)
        except OSError:
            logger.warning(
                "%s has no feature extractor (preprocessor_config.json); using the default "
                "settings, so predictions may be off. Retrain it with this version of "
                "bioamla, or copy the base model's preprocessor_config.json beside it.",
                model_path,
            )
    return ASTFeatureExtractor()


@lru_cache(maxsize=4)
def _saved_feature_extractor(model_path: str) -> "ASTFeatureExtractor":
    ASTFeatureExtractor, _ = _require_transformers()
    return ASTFeatureExtractor.from_pretrained(model_path)


def get_cached_feature_extractor(model_path: str | None = None) -> "ASTFeatureExtractor":
    """:func:`load_feature_extractor`, reusing the last few models' extractors.

    Only an extractor loaded from a model is cached, so one saved later (a model
    retrained into the same folder) is picked up.

    Args:
        model_path: A local model folder or Hugging Face ID.
    """
    if model_path:
        try:
            return _saved_feature_extractor(model_path)
        except OSError:
            pass
    return load_feature_extractor(model_path)


def load_pretrained_ast_model(
    model_path: str, use_fp16: bool = False, use_compile: bool = False
) -> "AutoModelForAudioClassification":
    """
    Load a pre-trained AST model from a path or HuggingFace identifier.

    Args:
        model_path: Path to the model directory or HuggingFace model identifier.
        use_fp16: If True, load the model in half precision (FP16).
        use_compile: If True, wrap the model with ``torch.compile()`` (PyTorch 2.0+).

    Returns:
        The loaded AST model, ready for inference.

    Raises:
        ModelError: If the model cannot be loaded.
    """
    torch = _require_torch()
    _, AutoModelForAudioClassification = _require_transformers()

    is_local_path = Path(model_path).exists() or model_path.startswith(("./", "../"))
    torch_dtype = torch.float16 if use_fp16 else None

    try:
        if is_local_path:
            model = AutoModelForAudioClassification.from_pretrained(
                model_path, device_map="auto", local_files_only=True, torch_dtype=torch_dtype
            )
        else:
            model = AutoModelForAudioClassification.from_pretrained(
                model_path, device_map="auto", torch_dtype=torch_dtype
            )
    except Exception as e:
        raise ModelError(f"Failed to load AST model from {model_path}: {e}") from e

    if use_compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    return model


def mono_waveform(waveform_tensor: "torch.Tensor") -> "np.ndarray":
    """A waveform tensor as a 1-D numpy array, averaging channels to mono.

    ``(channels, samples)`` input is downmixed; ``(samples,)`` and
    ``(1, samples)`` pass through. The AST feature extractor treats a 2-D array as
    a batch, so a stereo file would otherwise become two inputs.
    """
    if waveform_tensor.ndim == 2 and waveform_tensor.shape[0] > 1:
        waveform_tensor = waveform_tensor.mean(dim=0)
    return waveform_tensor.squeeze().numpy()


def extract_features(
    waveform_tensor: "torch.Tensor",
    sample_rate: int,
    feature_extractor: Optional["ASTFeatureExtractor"] = None,
    device: Optional["torch.device"] = None,
) -> "torch.Tensor":
    """
    Extract AST input features from an audio waveform tensor.

    Args:
        waveform_tensor: Audio waveform as a tensor.
        sample_rate: Sampling rate of the audio.
        feature_extractor: Optional cached feature extractor.
        device: Optional device for the output tensor.

    Returns:
        Extracted features (``input_values``) ready for model input.

    """
    torch = _require_torch()

    waveform_np = mono_waveform(waveform_tensor)

    if feature_extractor is None:
        feature_extractor = get_cached_feature_extractor()

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    inputs = feature_extractor(
        waveform_np, sampling_rate=sample_rate, padding="max_length", return_tensors="pt"
    ).to(device)

    return inputs.input_values


def _on_model_device(input_values, model, torch):
    """The input on the model's device and floating dtype. A model loaded with
    ``device_map="auto"`` may sit on a GPU (CUDA or Apple MPS) while features are
    made on the CPU."""
    param = next(iter(model.parameters()), None)
    if isinstance(param, torch.Tensor):
        dtype = param.dtype if param.dtype.is_floating_point else None
        return input_values.to(device=param.device, dtype=dtype)
    return input_values


def _refuse_multi_label(model: Any) -> None:
    """These helpers take the single best class (argmax); a multi-label model scores each
    class on its own and is predicted with :class:`bioamla.ml.inference.ASTInference`."""
    config = getattr(model, "config", None)
    if getattr(config, "problem_type", None) == "multi_label_classification":
        raise InvalidInputError(
            "This is a multi-label model; predict with ASTInference (models ast predict), "
            "which reports every label above a threshold"
        )


def ast_predict(input_values: "torch.Tensor", model: "AutoModelForAudioClassification") -> str:
    """
    Run an AST model on preprocessed features and return the predicted label.

    Args:
        input_values: Preprocessed audio features from the feature extractor.
        model: The AST model to use for prediction.

    Returns:
        The predicted class label.

    Raises:
        InvalidInputError: If ``model`` is a multi-label model.
        ModelError: If inference fails.
    """
    _refuse_multi_label(model)
    torch = _require_torch()
    try:
        input_values = _on_model_device(input_values, model, torch)
        with torch.inference_mode():
            outputs = model(input_values)
        predicted_class_idx = outputs.logits.argmax(-1).item()
        return model.config.id2label[predicted_class_idx]
    except Exception as e:
        raise ModelError(f"AST prediction failed: {e}") from e


def ast_predict_batch(
    input_values: "torch.Tensor", model: "AutoModelForAudioClassification"
) -> list[str]:
    """
    Run an AST model on a batch of preprocessed features.

    Args:
        input_values: Batched preprocessed audio features.
        model: The AST model to use for prediction.

    Returns:
        Predicted class labels, one per item in the batch.

    Raises:
        InvalidInputError: If ``model`` is a multi-label model.
        ModelError: If inference fails.
    """
    _refuse_multi_label(model)
    torch = _require_torch()
    try:
        input_values = _on_model_device(input_values, model, torch)
        with torch.inference_mode():
            outputs = model(input_values)
        predicted_indices = outputs.logits.argmax(dim=-1).cpu().tolist()
        return [model.config.id2label[idx] for idx in predicted_indices]
    except Exception as e:
        raise ModelError(f"AST batch prediction failed: {e}") from e


def ast_logits_batch(
    input_values: "torch.Tensor", model: "AutoModelForAudioClassification"
) -> list[list[float]]:
    """
    Run an AST model on a batch of preprocessed features and return its raw scores.

    Unlike :func:`ast_predict_batch`, this works for a multi-label model too: each
    row holds one logit per class, in ``model.config.id2label`` order.

    Args:
        input_values: Batched preprocessed audio features.
        model: The AST model to use.

    Returns:
        One list of logits per item in the batch.

    Raises:
        ModelError: If inference fails.
    """
    torch = _require_torch()
    try:
        input_values = _on_model_device(input_values, model, torch)
        with torch.inference_mode():
            outputs = model(input_values)
        return outputs.logits.float().cpu().tolist()
    except Exception as e:
        raise ModelError(f"AST batch inference failed: {e}") from e


def wav_ast_inference(wave_path: str, model_path: str, sample_rate: int) -> str:
    """
    Run AST inference on a single audio file and return one prediction.

    Loads the file, resamples, loads the model, and returns a single predicted
    label for the entire file.

    Args:
        wave_path: Path to the audio file to classify.
        model_path: Path to the pre-trained AST model.
        sample_rate: Target sampling rate for preprocessing.

    Returns:
        The predicted class label.

    Raises:
        InvalidInputError: If the model is a multi-label model.
        ModelError: If loading or inference fails.
    """
    torch = _require_torch()
    load_waveform_tensor, resample_waveform_tensor, _ = _torchaudio_helpers()

    try:
        waveform, orig_freq = load_waveform_tensor(wave_path)
    except Exception as e:
        raise ModelError(f"Failed to load audio {wave_path}: {e}") from e

    waveform = resample_waveform_tensor(waveform, orig_freq, sample_rate)
    feature_extractor = get_cached_feature_extractor(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_values = extract_features(waveform, sample_rate, feature_extractor, device)
    model = load_pretrained_ast_model(model_path)
    return ast_predict(input_values, model)
