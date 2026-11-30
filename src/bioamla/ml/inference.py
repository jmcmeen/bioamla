"""
AST Model Inference
===================

High-level inference for Audio Spectrogram Transformer (AST) models:
:class:`ASTInference` covers whole-file prediction (:meth:`ASTInference.predict`,
:meth:`ASTInference.predict_topk`) and segmented prediction
(:meth:`ASTInference.predict_segments`). Directory / CSV batch wrappers live in
:mod:`bioamla.ml.batch`.

PyTorch / transformers / torchaudio ship in the base install but are imported
lazily so this module imports fast. Load / inference failures raise
:class:`~bioamla.exceptions.ModelError`.

Example:
    from bioamla.ml import ASTInference

    inference = ASTInference(model_path="./my_model")
    result = inference.predict("audio.wav")
    segments = inference.predict_segments("audio.wav", clip_length=3, overlap=0)
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

from bioamla.exceptions import InvalidInputError, ModelError
from bioamla.ml.ast import mono_waveform

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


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


@dataclass
class ASTPredictionResult:
    """Result from a single AST inference (one clip or segment).

    Distinct from :class:`bioamla.ml.base.PredictionResult`; this is the flat,
    inference-oriented shape returned by :class:`ASTInference` and consumed by
    the ``models ast predict`` CLI command.
    """

    filepath: str
    start_time: float
    end_time: float
    predicted_label: str
    confidence: float
    logits: list[float] | None = None
    top_k_labels: list[str] | None = None
    top_k_scores: list[float] | None = None
    #: A multi-label model's labels at or above its threshold, best first, with their
    #: scores (``None`` for a single-label model; empty when it heard nothing).
    detected: list[tuple[str, float]] | None = None

    @property
    def margin(self) -> float | None:
        """Top-1 minus top-2 confidence, when the ranked labels hold at least two.

        ``None`` for a multi-label model: its scores are independent, so the gap
        between two of them says nothing about how sure the top one is."""
        if self.detected is not None:
            return None
        scores = self.top_k_scores or []
        return scores[0] - scores[1] if len(scores) >= 2 else None

    def ranked(self) -> dict[str, Any]:
        """The ranked labels as JSON reports them: ``top`` (``[{"label",
        "confidence"}]``, best first) and ``margin``; empty when not ranked."""
        ranked: dict[str, Any] = {}
        if self.top_k_labels is not None:
            ranked = {"top": self.top(), "margin": self.margin}
        if self.detected is not None:
            ranked["labels"] = [
                {"label": label, "confidence": score} for label, score in self.detected
            ]
        return ranked

    def ranked_cells(self) -> dict[str, str]:
        """The ranked labels as CSV cells: ``margin`` and ``top``
        (``label:confidence;...``, best first), empty without them."""
        margin = "" if self.margin is None else f"{self.margin:.6f}"
        ranked = ";".join(f"{t['label']}:{t['confidence']:.6f}" for t in self.top() or [])
        return {"margin": margin, "top": ranked}

    def top(self) -> list[dict[str, float | str]] | None:
        """The ranked labels as ``[{"label", "confidence"}, ...]`` (``None`` without them)."""
        if self.top_k_labels is None:
            return None
        return [
            {"label": label, "confidence": score}
            for label, score in zip(self.top_k_labels, self.top_k_scores or [], strict=False)
        ]


class ASTInference:
    """
    High-level inference engine for AST models.

    Handles model loading, feature extraction, and prediction for audio
    classification.

    Raises:
        ModelError: If the model cannot be loaded.
    """

    def __init__(
        self,
        model_path: str,
        sample_rate: int = 16000,
        device: Union[str, "torch.device"] | None = None,
        threshold: float = 0.5,
    ):
        """
        Initialize the inference engine and load the model.

        Args:
            model_path: Path to the trained AST model or a HuggingFace identifier.
            sample_rate: Target sample rate for audio preprocessing.
            device: Inference device (auto-detected if None).
            threshold: For a multi-label model, the score a label needs to be
                reported (each class is scored on its own, 0 to 1).

        Raises:
            ModelError: If the model cannot be loaded.
            InvalidInputError: If ``threshold`` isn't between 0 and 1.
        """
        if not 0 <= threshold <= 1:
            raise InvalidInputError(f"threshold must be between 0 and 1, got {threshold}")
        self.threshold = threshold
        torch = _require_torch()
        _, AutoModelForAudioClassification = _require_transformers()
        from bioamla.ml.device import get_device

        self.model_path = model_path
        self.sample_rate = sample_rate
        self.device = device if device else get_device()
        if isinstance(self.device, str):
            self.device = torch.device(self.device)

        logger.info(f"Loading model from {model_path}")
        try:
            self.model = AutoModelForAudioClassification.from_pretrained(
                model_path, device_map="auto"
            )
        except Exception as e:
            raise ModelError(f"Failed to load AST model from {model_path}: {e}") from e
        # device_map="auto" may place the weights somewhere other than self.device
        # (e.g. Apple's MPS, which get_device() does not select); inputs are sent to
        # self.device, so the model must be there too.
        self.model.to(self.device)

        # Load feature extractor (fall back to default if config is absent).
        from bioamla.ml.ast import load_feature_extractor

        self.feature_extractor = load_feature_extractor(model_path)

        self.id2label = self.model.config.id2label
        self.label2id = self.model.config.label2id
        # A multi-label model scores each class on its own (sigmoid): it reports every
        # label at or above the threshold, or none.
        self.multi_label = (
            getattr(self.model.config, "problem_type", None) == "multi_label_classification"
        )
        kind = "multi-label, " if self.multi_label else ""
        logger.info(f"Model loaded ({kind}{len(self.id2label)} classes)")

    def predict(
        self, audio_path: str, return_logits: bool = False, top_k: int = 0
    ) -> ASTPredictionResult:
        """
        Run inference on a single audio file (treated as one clip).

        Args:
            audio_path: Path to the audio file.
            return_logits: Include raw logits in the result if True.
            top_k: Also rank the ``top_k`` most likely labels (``top_k_labels`` /
                ``top_k_scores``; 0: don't).

        Returns:
            An :class:`ASTPredictionResult`.

        Raises:
            ModelError: If loading the audio or running inference fails.
        """
        waveform = self._load(audio_path)
        return self._classify(
            waveform, audio_path, 0.0, waveform.shape[1] / self.sample_rate,
            return_logits=return_logits, top_k=top_k,
        )  # fmt: skip

    def predict_topk(
        self,
        audio_path: str,
        *,
        top_k: int = 5,
        min_confidence: float = 0.0,
    ) -> ASTPredictionResult:
        """
        Run inference on a single file, returning the top-k labels and scores.

        The top-1 label/confidence populate ``predicted_label``/``confidence`` as
        usual; ``top_k_labels`` / ``top_k_scores`` hold the ranked top-k
        predictions whose probability is at least ``min_confidence``.

        Args:
            audio_path: Path to the audio file.
            top_k: Number of top predictions to keep (at least 1).
            min_confidence: Drop predictions below this probability.

        Returns:
            An :class:`ASTPredictionResult` with top-k fields populated.

        Raises:
            ModelError: If loading the audio or running inference fails.
        """
        result = self.predict(audio_path, top_k=max(top_k, 1))
        kept = [
            (label, score)
            for label, score in zip(
                result.top_k_labels or [], result.top_k_scores or [], strict=True
            )  # fmt: skip
            if score >= min_confidence
        ]
        result.top_k_labels = [label for label, _ in kept]
        result.top_k_scores = [score for _, score in kept]
        return result

    def predict_segments(
        self,
        audio_path: str,
        clip_length: int = 10,
        overlap: int = 0,
        return_logits: bool = False,
        top_k: int = 0,
    ) -> list[ASTPredictionResult]:
        """
        Run inference on an audio file split into segments.

        Args:
            audio_path: Path to the audio file.
            clip_length: Duration of each segment in seconds.
            overlap: Overlap between segments in seconds.
            return_logits: Include raw logits in each result if True.
            top_k: Also rank each segment's ``top_k`` most likely labels
                (``top_k_labels`` / ``top_k_scores``; 0: don't).

        Returns:
            A list of :class:`ASTPredictionResult`, one per segment.

        Raises:
            ModelError: If loading the audio or running inference fails.
        """
        _, _, split_waveform_tensor = _torchaudio_helpers()
        waveform = self._load(audio_path)
        segments = split_waveform_tensor(waveform, self.sample_rate, clip_length, overlap)
        return [
            self._classify(
                segment,
                audio_path,
                start_sample / self.sample_rate,
                end_sample / self.sample_rate,
                return_logits=return_logits,
                top_k=top_k,
            )  # fmt: skip
            for segment, start_sample, end_sample in segments
        ]

    def _load(self, audio_path: str) -> "torch.Tensor":
        """The file's waveform at the model's sample rate."""
        load_waveform_tensor, resample_waveform_tensor, _ = _torchaudio_helpers()
        try:
            waveform, orig_sr = load_waveform_tensor(audio_path)
        except Exception as e:
            raise ModelError(f"Failed to load audio {audio_path}: {e}") from e
        if orig_sr != self.sample_rate:
            waveform = resample_waveform_tensor(waveform, orig_sr, self.sample_rate)
        return waveform

    def _classify(
        self,
        waveform: "torch.Tensor",
        audio_path: str,
        start: float,
        end: float,
        *,
        return_logits: bool,
        top_k: int,
    ) -> ASTPredictionResult:
        """Classify one clip. The predicted label is the first of the ranked labels,
        so the two always agree (also on a tie)."""
        torch = _require_torch()
        inputs = self._extract_features(waveform)
        try:
            with torch.inference_mode():
                outputs = self.model(inputs)
        except Exception as e:
            raise ModelError(f"AST inference failed for {audio_path}: {e}") from e
        logits = outputs.logits[0]
        if self.multi_label:
            probs = torch.sigmoid(logits)
            labels, scores = self._rank(probs, len(probs))
            detected = [(label, score) for label, score in zip(labels, scores, strict=True)
                        if score >= self.threshold]  # fmt: skip
            labels, scores = labels[: max(top_k, 1)], scores[: max(top_k, 1)]
            # Every label at or above the threshold, joined with ";"; empty for none.
            predicted = ";".join(label for label, _ in detected)
            confidence = detected[0][1] if detected else scores[0]
        else:
            probs = torch.softmax(logits, dim=-1)
            labels, scores = self._rank(probs, max(top_k, 1))
            detected = None
            predicted, confidence = labels[0], scores[0]
        return ASTPredictionResult(
            filepath=audio_path,
            start_time=start,
            end_time=end,
            predicted_label=predicted,
            confidence=confidence,
            detected=detected,
            logits=logits.cpu().tolist() if return_logits else None,
            top_k_labels=labels if top_k > 0 else None,
            top_k_scores=scores if top_k > 0 else None,
        )

    def _rank(self, probs: "torch.Tensor", top_k: int) -> tuple[list[str], list[float]]:
        """The ``top_k`` most likely labels and their probabilities, best first."""
        torch = _require_torch()
        scores, indices = torch.topk(probs, min(top_k, probs.shape[-1]))
        return (
            [self.id2label[int(i)] for i in indices.cpu().tolist()],
            [float(v) for v in scores.cpu().tolist()],
        )

    def _extract_features(self, waveform: "torch.Tensor") -> "torch.Tensor":
        """Extract feature-extractor input values from a waveform tensor."""
        waveform_np = mono_waveform(waveform)
        inputs = self.feature_extractor(
            waveform_np, sampling_rate=self.sample_rate, padding="max_length", return_tensors="pt"
        )
        return inputs.input_values.to(self.device)
