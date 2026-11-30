"""
bioamla.ml — machine-learning domain.
=====================================

Audio Spectrogram Transformer (AST) inference, training, and embeddings, on top
of the device / base-model foundations.

PyTorch / torchaudio / transformers come with the ``ml`` extra
(``pip install bioamla[ml]``) and are imported lazily inside functions/methods so
this package imports fast. Training runs can report to any
:class:`~bioamla.protocols.ExperimentTracker`; :class:`MLflowTracker`,
:class:`TensorBoardTracker` and :class:`JsonlTracker` are included. Load / inference
failures raise :class:`~bioamla.exceptions.ModelError`.

Importing it sets ``HF_DEACTIVATE_ASYNC_LOAD=1`` in the process environment unless
it's already set, so transformers loads model weights serially (its threaded loading
can deadlock); this applies to every transformers model the process loads. Set the
variable to ``0`` before importing to keep threaded loading.

Example:
    >>> from bioamla.ml import ASTInference
    >>> inference = ASTInference(model_path="bioamla/scp-frogs")
    >>> result = inference.predict("audio.wav")
    >>> print(result.predicted_label, result.confidence)
"""

# Imports are grouped logically below but kept import-sorted (ruff/isort):
# device + base are the preserved foundations; ast / ast_model / ast_service /
# inference / embedding / batch are the folded ml-domain modules.
from bioamla._extras import require_extra

# Fail early, with the install command, if the [ml] extra is missing.
require_extra("ml", "bioamla.ml")

import os  # noqa: E402

# transformers loads weights on a thread pool, and a worker can deadlock in
# safetensors' one-time initialisation while holding the GIL; load serially unless
# the user asked otherwise (HF_DEACTIVATE_ASYNC_LOAD=0).
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from bioamla.ml.ast import (
    InferenceConfig,
    ast_logits_batch,
    ast_predict,
    ast_predict_batch,
    extract_features,
    get_cached_feature_extractor,
    load_feature_extractor,
    load_pretrained_ast_model,
    wav_ast_inference,
)
from bioamla.ml.ast_model import ASTModel

# --- AST service-level operations --------------------------------------------
from bioamla.ml.ast_service import (
    EvaluationResult,
    TrainProgress,
    TrainResult,
    evaluate_directory,
    extract_embeddings_file,
    get_model_info,
    predict_file,
)
from bioamla.ml.base import (
    AudioDataset,
    BaseAudioModel,
    BatchPredictionResult,
    ModelBackend,
    ModelConfig,
    PredictionResult,
    create_dataloader,
    get_model_class,
    list_models,
    register_model,
)

# --- Batch wrappers ----------------------------------------------------------
from bioamla.ml.batch import (
    batch_embed,
    batch_embed_files,
    batch_predict,
    batch_predict_files,
    batch_predict_segments,
)
from bioamla.ml.device import (
    DeviceContext,
    get_current_device_index,
    get_device,
    get_device_count,
    get_device_info,
    get_device_name,
    get_device_string,
    is_cuda_available,
    move_to_device,
)

# --- Embeddings --------------------------------------------------------------
from bioamla.ml.embedding import (
    BatchEmbeddingResult,
    EmbeddingConfig,
    EmbeddingExtractor,
    EmbeddingResult,
    extract_embeddings,
    extract_embeddings_batch,
    get_ast_model_info,
    load_embeddings,
    save_embeddings,
)

# --- On files: classify, evaluate, embed --------------------------------------
from bioamla.ml.files import (
    EvaluationReport,
    FilePredictions,
    SavedEmbeddings,
    classify_file,
    embed_file,
    evaluate_model,
    evaluation_csv_rows,
    evaluation_text,
)

# --- High-level inference ----------------------------------------------------
from bioamla.ml.inference import (
    ASTInference,
    ASTPredictionResult,
)

# --- Preprocessing / augmentation --------------------------------------------
from bioamla.ml.preprocessing import BioamlaPreprocessor, SpectrogramAugmentationConfig
from bioamla.ml.trackers import JsonlTracker, MLflowTracker, TensorBoardTracker

# --- Training -----------------------------------------------------------------
from bioamla.ml.train_config import (
    AST_TRAIN_DEFAULTS,
    TrainPlan,
    check_train_options,
    resolve_train_options,
    train_ast_from_options,
    write_train_config,
)
from bioamla.ml.training import train_ast

__all__ = [
    # Device
    "get_device",
    "get_device_string",
    "move_to_device",
    "is_cuda_available",
    "get_device_count",
    "get_current_device_index",
    "get_device_name",
    "get_device_info",
    "DeviceContext",
    # Base
    "ModelBackend",
    "ModelConfig",
    "PredictionResult",
    "BatchPredictionResult",
    "BaseAudioModel",
    "AudioDataset",
    "create_dataloader",
    "register_model",
    "get_model_class",
    "list_models",
    # AST core
    "ASTModel",
    "InferenceConfig",
    "ast_predict",
    "ast_logits_batch",
    "ast_predict_batch",
    "extract_features",
    "get_cached_feature_extractor",
    "load_feature_extractor",
    "load_pretrained_ast_model",
    "wav_ast_inference",
    # AST service-level
    "predict_file",
    "evaluate_directory",
    "extract_embeddings_file",
    "get_model_info",
    "EvaluationResult",
    "TrainProgress",
    "TrainResult",
    "train_ast",
    "JsonlTracker",
    "MLflowTracker",
    "TensorBoardTracker",
    "write_train_config",
    "EvaluationReport",
    "classify_file",
    "FilePredictions",
    "SavedEmbeddings",
    "embed_file",
    "evaluate_model",
    "evaluation_csv_rows",
    "evaluation_text",
    "AST_TRAIN_DEFAULTS",
    "resolve_train_options",
    "train_ast_from_options",
    "check_train_options",
    "TrainPlan",
    # Inference
    "ASTInference",
    "ASTPredictionResult",
    # Embeddings
    "EmbeddingConfig",
    "EmbeddingResult",
    "BatchEmbeddingResult",
    "EmbeddingExtractor",
    "extract_embeddings",
    "extract_embeddings_batch",
    "save_embeddings",
    "load_embeddings",
    "get_ast_model_info",
    # Batch
    "batch_predict_files",
    "batch_predict_segments",
    "batch_embed_files",
    "batch_predict",
    "batch_embed",
    # Preprocessing / augmentation
    "SpectrogramAugmentationConfig",
    "BioamlaPreprocessor",
]
