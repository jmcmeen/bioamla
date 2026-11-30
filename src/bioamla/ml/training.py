"""AST fine-tuning as a parameter-driven library function.

:func:`train_ast` fine-tunes an Audio Spectrogram Transformer on a custom
dataset and returns a :class:`~bioamla.ml.ast_service.TrainResult`. It ingests
data through parameters (no config-file reading here — the CLI layer maps flags
or a TOML config onto these parameters). All heavy dependencies (torch,
transformers, datasets, scikit-learn) are imported inside the function so importing
this module stays light.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bioamla.common.log import log_fields
from bioamla.exceptions import DependencyError, TrainingCancelled, TrainingError
from bioamla.ml.ast_service import TrainProgress, TrainResult
from bioamla.protocols import ExperimentTracker, OnTrainProgress, RunStatus, ShouldStop

if TYPE_CHECKING:
    from collections.abc import Callable

    from bioamla.datasets.augmentation import WaveformAugmentationConfig

logger = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SAMPLING_RATE = 16000

# Map metadata.csv split values (and common aliases) onto HF split keys.
_SPLIT_ALIAS = {
    "train": "train",
    "training": "train",
    "test": "test",
    "testing": "test",
    "eval": "test",
    "evaluation": "test",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "dev": "validation",
}


def decode_example_audio(
    audio: str | dict[str, Any],
    sampling_rate: int | None,
    max_seconds: float | None = None,
    start: float = 0.0,
) -> Any:
    """A training example's audio as a mono float32 array at ``sampling_rate`` (``None``:
    as stored), or only ``max_seconds`` of it (``None``: to the end) from ``start``
    seconds in.

    A window is read without decoding the rest of the file where the format allows
    (WAV, FLAC, OGG, and anything ffmpeg can seek), so a long recording costs only
    the seconds the model sees.

    ``audio`` is a file path (local datasets), or a ``datasets`` audio value left
    undecoded (``{"path", "bytes"}``): the file at ``path``, or the encoded ``bytes``
    (Hub datasets that embed their audio). Decoding goes through bioamla's own loader (soundfile, or ffmpeg
    for other formats), so it doesn't depend on the FFmpeg versions
    ``datasets``' decoder supports.

    Raises:
        AudioLoadError: If the audio can't be decoded.
        DependencyError: If decoding needs something that isn't installed (ffmpeg).
    """
    import io
    import os
    import tempfile

    import numpy as np

    from bioamla.audio import load_audio, load_audio_data
    from bioamla.audio.processing import resample_audio
    from bioamla.exceptions import AudioLoadError, NotFoundError

    def from_file(file: str) -> tuple[Any, int]:
        if max_seconds is None and not start:
            return load_audio(file)
        try:
            data = load_audio_data(file, start=start or None, duration=max_seconds)
        except NotFoundError as e:
            raise AudioLoadError(str(e)) from e
        return data.samples, data.sample_rate

    if isinstance(audio, str | Path):
        audio = {"path": str(audio)}
    data, path = audio.get("bytes"), audio.get("path")
    if data:
        import soundfile as sf

        try:
            with sf.SoundFile(io.BytesIO(data)) as f:
                sr = f.samplerate
                if start:
                    f.seek(min(round(start * sr), f.frames))
                frames = -1 if max_seconds is None else round(max_seconds * sr)
                wave = f.read(frames, dtype="float32", always_2d=True).mean(axis=1)
        except Exception:  # noqa: BLE001 - not a soundfile format: decode through a file
            suffix = Path(path).suffix if path else ""
            fd, tmp = tempfile.mkstemp(suffix=suffix)
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                wave, sr = from_file(tmp)
            finally:
                os.unlink(tmp)
    elif path:
        wave, sr = from_file(path)
    else:
        raise AudioLoadError("A training example has no audio (no path or bytes)")
    if start and len(wave) < sr * 0.025:
        # An event past the end of the file leaves less than one analysis frame: hear the
        # start instead, as for a row with no events.
        return decode_example_audio(audio, sampling_rate, max_seconds)
    if sampling_rate is not None and sr != sampling_rate:
        wave = resample_audio(wave, sr, sampling_rate)
    return np.asarray(wave, dtype=np.float32)


def _event_pairs(events: Any) -> list[tuple[float, float]]:
    """The usable ``(start, end)`` pairs in a row's events: finite, not negative, and
    ending no earlier than they start. Anything else is skipped."""
    import math

    pairs = []
    for item in () if events is None else events:
        try:
            begin, end = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(begin) and math.isfinite(end) and end >= begin >= 0:
            pairs.append((begin, end))
    return pairs


def event_window_start(events: Any, window: float | None, *, random: bool = False) -> float:
    """Where a window starts so that the ``window`` seconds the model hears are centred
    on an event.

    ``events`` holds ``[start, end]`` pairs in seconds (BirdSet's ``detected_events``);
    anything else in it is skipped. The first event is used, or a random one with
    ``random`` (a different window of the recording each time it is read, for
    training). No events, or no ``window``, start at 0.
    """
    import random as _random

    pairs = _event_pairs(events)
    if not pairs or not window:
        return 0.0
    begin, end = _random.choice(pairs) if random else pairs[0]
    return max(0.0, (begin + end) / 2 - window / 2)


class BatchPreprocessor:
    """Turns a batch of training examples into model inputs: decode the audio
    (:func:`decode_example_audio`), optionally augment it, and extract features.

    A module-level class, not a closure, so a ``DataLoader`` can hand it to worker
    processes (which pickle it when they are spawned, as on macOS and Windows).
    """

    def __init__(
        self,
        feature_extractor: Any,
        augmentations: Any = None,
        max_seconds: float | None = None,
        event_column: str | None = None,
        random_event: bool = False,
        heard_seconds: float | None = None,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.augmentations = augmentations
        self.max_seconds = max_seconds
        self.event_column = event_column
        self.random_event = random_event
        # The seconds of source audio the model hears, which the event is centred in.
        self.heard_seconds = heard_seconds or max_seconds

    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        rate = self.feature_extractor.sampling_rate
        audios = batch["input_values"]
        events = batch[self.event_column] if self.event_column else [None] * len(audios)
        wavs = [
            decode_example_audio(
                audio,
                rate,
                self.max_seconds,
                event_window_start(found, self.heard_seconds, random=self.random_event),
            )
            for audio, found in zip(audios, events, strict=True)
        ]
        if self.augmentations is not None:
            wavs = [self.augmentations(w, sample_rate=rate) for w in wavs]
        name = self.feature_extractor.model_input_names[0]
        inputs = self.feature_extractor(wavs, sampling_rate=rate, return_tensors="pt")
        return {name: inputs.get(name), "labels": list(batch["labels"])}


# The AST feature extractor frames audio like Kaldi's fbank: 25 ms frames every 10 ms
# with torchaudio, or 400-sample frames every 160 samples at its sampling rate without
# it. Each frame depends only on its own samples, and the first ``max_length`` are kept.
_FBANK_FRAME_SECONDS = 0.025
_FBANK_HOP_SECONDS = 0.010
_FALLBACK_FRAME_SAMPLES = 400
_FALLBACK_HOP_SAMPLES = 160
# Extra audio past the last frame, so a resampler's edge effects stay out of it.
_WINDOW_MARGIN_SECONDS = 1.0


def model_input_seconds(feature_extractor: Any) -> float:
    """Seconds of audio, from the start, that decide an AST model's input.

    The feature extractor truncates to its first ``max_length`` frames (1024, about
    10.24 s), so decoding past this window changes nothing the model sees.
    """
    frames = feature_extractor.max_length
    kaldi = (frames - 1) * _FBANK_HOP_SECONDS + _FBANK_FRAME_SECONDS
    samples = (frames - 1) * _FALLBACK_HOP_SAMPLES + _FALLBACK_FRAME_SAMPLES
    fallback = samples / feature_extractor.sampling_rate
    return max(kaldi, fallback) + _WINDOW_MARGIN_SECONDS


def _dataframe_to_ast_dataset(df, label_column):
    """Build an HF ``Dataset`` (or ``DatasetDict`` when a usable ``split`` column exists).

    When every row carries a recognized split value, a ``DatasetDict`` is returned
    so the trainer consumes that fixed split instead of re-splitting at train time
    (the partition ``--mode column`` artifact). If the ``split`` column is absent
    or any row's split is empty/unrecognized, a flat ``Dataset`` is returned and
    the caller re-splits as before — rows are never silently dropped.

    Returns:
        ``(dataset, used_fixed_split)``.
    """
    from datasets import Dataset, DatasetDict

    cols = ["audio", label_column]

    if "split" not in df.columns:
        return Dataset.from_pandas(df[cols], preserve_index=False), False

    normalized = df["split"].astype(str).str.strip().str.lower().map(_SPLIT_ALIAS)
    if normalized.isna().any():
        return Dataset.from_pandas(df[cols], preserve_index=False), False

    splits: dict = {}
    for split_key, group in df.groupby(normalized):
        ds = Dataset.from_pandas(group[cols], preserve_index=False)
        splits[split_key] = ds

    return DatasetDict(splits), True


def _validate_augmentation(aug: WaveformAugmentationConfig) -> None:
    """Raise :class:`TrainingError` on inverted min/max ranges for *enabled* layers.

    Ranges for disabled transforms are ignored — a layer that isn't added can't
    misconfigure training.
    """
    checks = [
        (aug.add_noise, "noise SNR", aug.noise_min_snr, aug.noise_max_snr),
        (aug.gain or aug.gain_transition, "gain dB", aug.gain_min_db, aug.gain_max_db),
        (
            aug.clipping_distortion,
            "clipping percentile",
            aug.clipping_min_percentile,
            aug.clipping_max_percentile,
        ),
        (aug.time_stretch, "time-stretch rate", aug.time_stretch_min, aug.time_stretch_max),
        (aug.pitch_shift, "pitch-shift semitones", aug.pitch_shift_min, aug.pitch_shift_max),
    ]
    for enabled, name, lo, hi in checks:
        if enabled and lo > hi:
            raise TrainingError(f"Augmentation {name} min ({lo}) must be <= max ({hi})")


def _label_ids(dataset, label_column: str) -> tuple[list[str], dict[Any, int]]:
    """The class names of ``dataset`` and the id of each value in its label column.

    A ``ClassLabel`` column (integers, with the names in the dataset's features, as
    most Hub datasets have) gives the feature's names in the feature's order, so the
    model's ids are the dataset's. Any other column gives its distinct values, sorted;
    a name is the value as a string.

    Returns:
        ``(class_names, label_to_id)``: ``label_to_id`` maps a value of the column to
        its index in ``class_names``.

    Raises:
        TrainingError: If the column is missing or holds a list per row, a row has no
            label, or fewer than two classes occur.
    """
    from datasets import ClassLabel, Dataset

    splits = [dataset] if isinstance(dataset, Dataset) else list(dataset.values())
    if not splits or not isinstance(splits[0], Dataset):
        raise TrainingError("Dataset must be a Dataset or DatasetDict instance")
    if label_column not in splits[0].column_names:
        raise TrainingError(
            f"The dataset has no label column {label_column!r}. "
            f"Its columns: {splits[0].column_names}"
        )

    from bioamla.catalogs.huggingface import _check_single_label
    from bioamla.exceptions import InvalidInputError

    for split in splits:
        try:
            _check_single_label(split.features[label_column], label_column, "training")
        except InvalidInputError as e:
            raise TrainingError(str(e)) from e
    values = [value for split in splits for value in split[label_column]]
    # The classes the model learns from: the train split's (or the one dataset's).
    train = dataset.get("train", splits[0]) if not isinstance(dataset, Dataset) else dataset
    trained = list(train[label_column])
    unlabeled = sum(value is None for value in values)
    if unlabeled:
        raise TrainingError(
            f"{unlabeled} of {len(values)} rows have no label in column {label_column!r}; "
            "training needs one label per row"
        )

    feature = splits[0].features[label_column]
    if isinstance(feature, ClassLabel):
        # datasets hands back -1 (its "no label") and any other stray id as they are.
        unlabeled = sum(not 0 <= value < len(feature.names) for value in values)
        if unlabeled:
            raise TrainingError(
                f"{unlabeled} of {len(values)} rows have no label in column {label_column!r} "
                f"(an id outside its {len(feature.names)} classes); "
                "training needs one label per row"
            )
        _check_two_classes({feature.names[v] for v in trained}, label_column)
        return list(feature.names), {idx: idx for idx in range(len(feature.names))}
    distinct = sorted(set(values))
    _check_two_classes({str(v) for v in trained}, label_column)
    return [str(value) for value in distinct], {value: idx for idx, value in enumerate(distinct)}


def _check_two_classes(present: set[str], label_column: str) -> None:
    """Refuse training data with fewer than two classes: a classifier trained on one
    learns nothing, and its perfect accuracy would hide that."""
    if len(present) < 2:
        found = f"only {next(iter(present))!r}" if present else "none"
        raise TrainingError(
            f"The training rows' label column {label_column!r} holds {found}; training a "
            "classifier needs "
            "at least two classes. A sliced split (train[:N]) takes the first N rows, which "
            "may all be one class."
        )


def _is_list_feature(feature: Any) -> bool:
    """Whether a ``datasets`` feature holds a list per row."""
    from datasets import LargeList, List, Sequence

    return isinstance(feature, List | LargeList | Sequence)


def _multi_label_ids(dataset, label_column: str) -> tuple[list[str], dict[Any, int]]:
    """The class names of a multi-label ``dataset`` and the id of each value that occurs
    in its label column's lists.

    A list of ``ClassLabel`` ids gives the feature's names in its order; a list of
    strings gives their distinct values, sorted. A missing list counts as empty (no
    event).

    Raises:
        TrainingError: If an id is outside the ``ClassLabel``'s classes, a class name
            contains ``;``, or the training rows hold fewer than two classes.
    """
    from datasets import ClassLabel, Dataset

    splits = [dataset] if isinstance(dataset, Dataset) else list(dataset.values())
    train = dataset if isinstance(dataset, Dataset) else dataset.get("train", splits[0])
    inner = splits[0].features[label_column].feature
    rows = [
        [v for v in row or [] if v is not None] for split in splits for row in split[label_column]
    ]
    if isinstance(inner, ClassLabel):
        bad = sum(1 for row in rows for v in row if not 0 <= v < len(inner.names))
        if bad:
            raise TrainingError(
                f"{bad} label(s) in {label_column!r} are outside its {len(inner.names)} classes"
            )
        names, to_id = list(inner.names), {i: i for i in range(len(inner.names))}
        present = {inner.names[v] for row in train[label_column] for v in row or []}
    else:
        # Numbers sort as numbers (1, 2, 10), text as text.
        distinct = sorted({v for row in rows for v in row}, key=lambda v: (isinstance(v, str), v))
        names, to_id = [str(v) for v in distinct], {v: i for i, v in enumerate(distinct)}
        present = {str(v) for row in train[label_column] for v in row or []}
    clash = next((n for n in names if ";" in n), None)
    if clash is not None:
        raise TrainingError(
            f"The class {clash!r} in {label_column!r} contains ';', which separates a "
            "multi-label model's labels in its predictions"
        )
    _check_two_classes(present, label_column)
    unseen = sorted({names[to_id[v]] for row in rows for v in row} - present)
    if unseen:
        logger.warning(
            f"{len(unseen)} class(es) never occur in the training rows, so the model can't "
            f"learn them: {', '.join(unseen[:5])}" + (" ..." if len(unseen) > 5 else "")
        )
    empty = sum(1 for row in rows if not row)
    logger.info(
        f"Multi-label: {len(names)} classes; {empty} of {len(rows)} rows have no label (no event)"
    )
    return names, to_id


def _multi_hot(row: Any, label_to_id: dict[Any, int], num_labels: int) -> list[float]:
    """A row's labels as a multi-hot target: 1.0 for each class it holds."""
    target = [0.0] * num_labels
    for value in row or []:
        if value is not None:
            target[label_to_id[value]] = 1.0
    return target


def _checkpoint_step(path: str | None) -> int | None:
    """The training step a Trainer checkpoint directory (``.../checkpoint-<step>``) holds."""
    if not path:
        return None
    _, _, step = Path(path).name.rpartition("-")
    return int(step) if step.isdigit() else None


def multi_label_metrics(logits: Any, references: Any, threshold: float = 0.5) -> dict[str, float]:
    """Evaluation measures for a multi-label model.

    ``cmap`` is the macro average precision over the classes that occur in
    ``references`` (BirdSet's cmAP), ``auroc`` the macro ROC AUC over the classes that
    occur and are also absent somewhere, ``f1_micro``/``f1_macro`` count a class as
    predicted when its sigmoid score is at least ``threshold`` (compared on the logit
    scale; macro over the classes that occur or are predicted), and ``accuracy`` is the
    share of rows whose whole label set is predicted exactly.

    Raises:
        TrainingError: If ``threshold`` is not strictly between 0 and 1.
    """
    import math

    import numpy as np
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    if not 0 < threshold < 1:
        raise TrainingError(f"The threshold must be between 0 and 1, not {threshold}")

    # Ranked on the logits themselves: the sigmoid is monotonic, but rounds confident
    # logits to exactly 1.0, which would tie them. The threshold applies on its scale.
    scores = np.asarray(logits, dtype=np.float64)
    truth = np.asarray(references) >= 0.5
    predicted = scores >= math.log(threshold / (1 - threshold))
    occurs = truth.any(axis=0)
    both = occurs & ~truth.all(axis=0)
    cmap = (
        float(average_precision_score(truth[:, occurs], scores[:, occurs], average="macro"))
        if occurs.any()
        else 0.0
    )
    auroc = (
        float(roc_auc_score(truth[:, both], scores[:, both], average="macro"))
        if both.any()
        else 0.0
    )
    # Macro F1 over the classes that occur, like cmAP: one absent from the references and
    # the predictions alike would otherwise count as a zero.
    scored = occurs | predicted.any(axis=0)
    f1_macro = (
        float(f1_score(truth[:, scored], predicted[:, scored], average="macro", zero_division=0))
        if scored.any()
        else 0.0
    )
    return {
        "accuracy": float((predicted == truth).all(axis=1).mean()),
        "cmap": cmap,
        "auroc": auroc,
        "f1_micro": float(f1_score(truth, predicted, average="micro", zero_division=0)),
        "f1_macro": f1_macro,
    }


def _split_off_eval(dataset, num_labels: int, test_size: float = 0.2, *, stratify: bool = True):
    """Split ``dataset`` into ``train`` and ``test``, stratified by its ``labels`` column
    (or, without ``stratify``, as for multi-hot labels, shuffled).

    ``datasets`` stratifies only on a ``ClassLabel`` column, and ``labels`` holds plain
    integer ids. The split is drawn on the labels alone and the rows are then selected
    from ``dataset``: casting its column would rewrite every row, and a Hub dataset's
    rows carry the audio bytes. A dataset that can't be stratified (a class with a
    single example) gets a plain shuffled split, with a warning.
    """
    from datasets import ClassLabel, Dataset, DatasetDict

    if not stratify:
        return dataset.train_test_split(test_size=test_size, shuffle=True, seed=0)
    try:
        labels = Dataset.from_dict(
            {"row": list(range(len(dataset))), "labels": list(dataset["labels"])}
        ).cast_column("labels", ClassLabel(num_classes=num_labels))
        parts = labels.train_test_split(
            test_size=test_size, shuffle=True, seed=0, stratify_by_column="labels"
        )
    except ValueError as e:
        logger.warning(f"Stratified split failed ({e}). Using regular split.")
        return dataset.train_test_split(test_size=test_size, shuffle=True, seed=0)
    return DatasetDict(
        train=dataset.select(parts["train"]["row"]), test=dataset.select(parts["test"]["row"])
    )


def _is_local_path(train_dataset: str) -> bool:
    """Whether ``train_dataset`` can only be a local path, not a Hugging Face dataset ID
    (``name`` or ``owner/name``, with an optional ``:config``)."""
    dataset_id = train_dataset.rsplit(":", 1)[0] if ":" in train_dataset else train_dataset
    return (
        train_dataset.startswith((".", "/", "~"))
        or "\\" in train_dataset
        or train_dataset[1:3] == ":/"  # a Windows drive: C:/data
        or train_dataset.endswith("/")
        or dataset_id.count("/") > 1
    )


def _check_dataset_path(train_dataset: str) -> None:
    """Refuse a local dataset that can't be loaded: a path that exists but is neither a
    CSV or Parquet file nor a folder, or a path that doesn't exist (a ``.csv``, a
    ``.parquet``, or anything that
    can only be a path: ``./x``, ``/x``, ``~/x``, ``a/b/c``). Anything else that doesn't
    exist is taken as a Hugging Face dataset ID."""
    train_path = Path(train_dataset).expanduser()
    suffix = train_path.suffix.lower()
    if train_path.exists():
        if not (train_path.is_dir() or suffix in {".csv", ".parquet"}):
            raise TrainingError(
                f"Local path {train_dataset} exists but is neither a CSV or Parquet file "
                "nor a directory."
            )
    elif suffix == ".csv":
        raise TrainingError(f"Training CSV {train_dataset} does not exist")
    elif suffix == ".parquet":
        raise TrainingError(f"Training Parquet file {train_dataset} does not exist")
    elif _is_local_path(train_dataset):
        raise TrainingError(f"Training dataset path {train_dataset} does not exist")


def _load_hub_dataset(train_dataset: str, repo_id: str, config: str | None, split: str):
    """One split of the Hub dataset ``train_dataset`` names
    (:func:`bioamla.catalogs.huggingface.load_hub_dataset`: ``config`` is a config, or a
    folder of the repository), with a failure (no such dataset, config or split, a gated
    or script-based repo, no network) raised as a one-line :class:`TrainingError`."""
    from bioamla.catalogs.huggingface import load_hub_dataset

    try:
        return load_hub_dataset(repo_id, config, split=split)
    except Exception as e:  # noqa: BLE001 - datasets raises many types; all mean "not loaded"
        reason = " ".join(str(e).split()) or type(e).__name__
        raise TrainingError(
            f"Could not load {train_dataset!r} from the Hugging Face Hub "
            f"(it is not a local path either): {reason}"
        ) from e


def _load_train_dataset(train_dataset: str, split: str, category_label_column: str):
    """Resolve ``train_dataset`` (CSV / Parquet / folder of class folders / HF id) into a
    dataset.

    Returns ``(dataset, category_label_column)`` — the label column may be
    rewritten (``"label"`` for a folder of class folders, or the detected CSV column).
    """
    _check_dataset_path(train_dataset)
    train_path = Path(train_dataset).expanduser()

    if train_path.exists():
        if train_path.is_file() and train_path.suffix.lower() == ".csv":
            return _load_csv_dataset(train_path, category_label_column)
        if train_path.is_file():  # _check_dataset_path let only a .parquet through
            return _load_parquet_dataset(train_path, split), category_label_column
        # A dataset directory carrying a metadata.csv (from `dataset
        # extract-clips`/`partition` or `catalogs hf pull-dataset`) is loaded
        # via that CSV, so a populated `split` column and the reorganized
        # `train/val/test/<label>/` layout from `partition --mode subdirs` are
        # both honored. A folder of Parquet files is a downloaded Hub dataset.
        # Otherwise the folder's class subfolders are the labels.
        metadata_csv = train_path / "metadata.csv"
        if metadata_csv.exists():
            return _load_csv_dataset(metadata_csv, category_label_column)
        if _parquet_files(train_path):
            return _load_parquet_dataset(train_path, split), category_label_column
        return _load_directory_dataset(train_path, train_dataset, split, category_label_column)

    if ":" in train_dataset:
        # HuggingFace dataset with config (e.g., 'samuelstevens/BirdSet:HSN')
        dataset_name, config_name = train_dataset.rsplit(":", 1)
        logger.info(f"Loading from HuggingFace Hub: {dataset_name} (config: {config_name})")
        dataset = _load_hub_dataset(train_dataset, dataset_name, config_name, split)
        return dataset, category_label_column
    if train_dataset.rsplit("/", 1)[-1].lower() == "birdset":
        from bioamla.catalogs.huggingface import BIRDSET_PARQUET_REPO, BIRDSET_SUBSETS

        raise TrainingError(
            f"BirdSet has several subsets; name one after a colon, e.g. "
            f"'{BIRDSET_PARQUET_REPO}:HSN'. Its subsets: {', '.join(BIRDSET_SUBSETS)}"
        )

    logger.info(f"Loading from HuggingFace Hub: {train_dataset}")
    return _load_hub_dataset(train_dataset, train_dataset, None, split), category_label_column


def _with_eval_split(dataset, train_dataset: str, split: str, eval_split: str, label_column):
    """``dataset`` (the ``split`` of ``train_dataset``) with ``eval_split`` loaded beside it
    as the ``test`` split that training evaluates on.

    Raises:
        TrainingError: If ``train_dataset`` has fixed splits of its own, ``eval_split`` is
            ``split``, or it can't be loaded.
    """
    from datasets import ClassLabel, DatasetDict

    if isinstance(dataset, DatasetDict):
        raise TrainingError(
            f"{train_dataset} has fixed splits ({', '.join(sorted(dataset))}) and is "
            "its split column (or split folders) decides what it evaluates on, so "
            "eval_split (--eval-split) doesn't apply to it"
        )
    _check_eval_split(train_dataset, split, eval_split)
    evaluation, _ = _load_train_dataset(train_dataset, eval_split, label_column)
    if isinstance(evaluation, DatasetDict):  # not reached: only fixed-split sources give one
        raise TrainingError(f"Could not load the split {eval_split!r} of {train_dataset}")
    if label_column not in evaluation.column_names:
        raise TrainingError(
            f"The split {eval_split!r} of {train_dataset} has no label column "
            f"{label_column!r}. Its columns: {evaluation.column_names}"
        )
    trained, evaluated = dataset.features[label_column], evaluation.features[label_column]
    # The same kind stored differently (string and large_string, int64 and int32, as
    # shards written by different tools are) needs nothing: labels are matched by their
    # Python value, and a cast would rewrite the whole split, audio included.
    if trained != evaluated and not _same_label_kind(trained, evaluated):
        raise TrainingError(
            f"The label column {label_column!r} differs between the splits {split!r} "
            f"({trained}) and {eval_split!r} ({evaluated}), so their labels can't be matched"
        )
    if not isinstance(trained, ClassLabel):
        unseen = sorted(
            {str(v) for v in evaluation[label_column]} - {str(v) for v in dataset[label_column]}
        )
        if unseen:
            logger.warning(
                f"{len(unseen)} label(s) of the split {eval_split!r} never occur in "
                f"{split!r}, so the model can't learn them: {', '.join(unseen[:5])}"
                + (" ..." if len(unseen) > 5 else "")
            )
    return DatasetDict(train=dataset, test=evaluation)


def _same_label_kind(a: Any, b: Any) -> bool:
    """Whether two label features hold the same kind of label: both strings, both
    integers, or ClassLabels with the same names."""
    from datasets import ClassLabel, Value

    if isinstance(a, ClassLabel) or isinstance(b, ClassLabel):
        return isinstance(a, ClassLabel) and isinstance(b, ClassLabel) and a.names == b.names
    if not (isinstance(a, Value) and isinstance(b, Value)):
        return False

    def kind(dtype: str) -> str:
        if dtype in ("string", "large_string"):
            return "text"
        if dtype.startswith(("int", "uint")):
            return "integer"
        return dtype

    return kind(a.dtype) == kind(b.dtype)


def _use_audio_column(dataset, audio_column: str | None, label_column: str, train_dataset: str):
    """``dataset`` with its audio in the column ``audio``, where training looks for it.

    A Hub dataset (or Parquet files) may keep the audio under another name
    (``recording``, ``path``, ``wav``): the column with an ``Audio`` feature is used, or
    ``audio_column`` when given, and renamed (a metadata change, nothing is rewritten).
    Local CSV and folder datasets already have an ``audio`` column of resolved paths.

    Raises:
        TrainingError: If ``audio_column`` isn't a column, is the label column, or is
            given for a CSV or folder dataset; or if a split has no column holding audio.
    """
    from datasets import Dataset, DatasetDict

    path = Path(train_dataset).expanduser()
    parquet = path.suffix.lower() == ".parquet" or (
        path.is_dir() and not (path / "metadata.csv").exists() and bool(_parquet_files(path))
    )
    local_paths = path.exists() and not parquet  # a CSV or folder: resolved file paths
    if audio_column is not None and local_paths:
        raise TrainingError(
            "audio_column (--audio-column) applies to a Hugging Face dataset or Parquet "
            f"files; {train_dataset} gives its audio as file paths already"
        )
    if audio_column is not None and audio_column == label_column:
        raise TrainingError(f"audio_column and the label column are both {label_column!r}")

    if isinstance(dataset, Dataset):
        return _audio_column_of(dataset, audio_column, label_column, train_dataset)
    # Each split on its own: an eval split's shards may name their columns differently.
    return DatasetDict(
        {
            name: _audio_column_of(part, audio_column, label_column, f"{train_dataset} [{name}]")
            for name, part in dataset.items()
        }
    )


def _audio_column_of(part, audio_column: str | None, label_column: str, where: str):
    """One split of :func:`_use_audio_column`."""
    from bioamla.catalogs.huggingface import _detect_audio_column
    from bioamla.exceptions import InvalidInputError
    from datasets import Audio

    features = part.features
    audio_features = [name for name, f in features.items() if isinstance(f, Audio)]
    if audio_column is None and (
        isinstance(features.get("audio"), Audio) or ("audio" in features and not audio_features)
    ):
        others = [f for f in audio_features if f != "audio"]
        if others:
            logger.info(f"{where}: also holding audio, not used: {', '.join(others)}")
        return part
    try:
        name = _detect_audio_column(features, audio_column)
    except InvalidInputError as e:
        raise TrainingError(
            f"{where}: {e}. Its columns: {list(features)}; name the audio column with "
            "audio_column (--audio-column)"
        ) from e
    if name == "audio":
        return part
    if "audio" in features:  # a column called audio that isn't the audio
        if label_column == "audio":
            raise TrainingError(
                f"{where}: the label column is called 'audio' and the audio is in {name!r}; "
                "rename the label column first"
            )
        part = part.remove_columns("audio")
    others = [f for f in audio_features if f != name]
    note = f" (also holding audio, not used: {', '.join(others)})" if others else ""
    logger.info(f"{where}: using the column {name!r} as the audio{note}")
    return part.rename_column(name, "audio")


def _has_named_splits(train_dataset: str) -> bool:
    """Whether ``train_dataset`` has named splits to load one by one: a Hugging Face
    dataset (not a local path) or a folder of Parquet files."""
    path = Path(train_dataset).expanduser()
    if not path.exists():
        return True
    return path.is_dir() and not (path / "metadata.csv").exists() and bool(_parquet_files(path))


def _check_event_column(dataset, event_column: str) -> None:
    """Refuse an ``event_column`` that isn't a column of every split, or doesn't hold a
    list per row.

    Raises:
        TrainingError: If so.
    """
    from datasets import Dataset, LargeList, List, Sequence

    parts = {"": dataset} if isinstance(dataset, Dataset) else dict(dataset)
    for name, part in parts.items():
        where = f" of the split {name!r}" if name else ""
        if event_column not in part.column_names:
            raise TrainingError(
                f"No event column {event_column!r} in the rows{where}. "
                f"Their columns: {part.column_names}"
            )
        if not isinstance(part.features[event_column], List | LargeList | Sequence):
            raise TrainingError(
                f"The event column {event_column!r}{where} holds "
                f"{part.features[event_column]}, not a list of [start, end] pairs per row"
            )
        if len(part) and not any(_event_pairs(row) for row in part[event_column]):
            logger.warning(
                f"No row{where} has a usable [start, end] pair in {event_column!r}, so "
                "training hears the start of each recording, as without --event-column"
            )


def _check_eval_split(train_dataset: str, split: str, eval_split: str) -> None:
    """Refuse an ``eval_split`` that can't be a separate split of ``train_dataset``.

    Only a Hugging Face dataset and a folder of Parquet files have named splits to load
    one by one. A CSV, a folder of class folders and a single Parquet file would load
    the same rows again, and the run would evaluate on what it trained on.

    Raises:
        TrainingError: If ``eval_split`` is ``split``, or ``train_dataset`` is a local
            source other than a Parquet folder.
    """
    if eval_split == split:
        raise TrainingError(
            f"eval_split (--eval-split) is the training split {split!r}; name another "
            "split, or leave it out to hold out 20% of the training split"
        )
    if not _has_named_splits(train_dataset):
        raise TrainingError(
            f"eval_split (--eval-split) takes a split of a Hugging Face dataset or a "
            f"folder of Parquet files; {train_dataset} has no named splits to load "
            "separately (a CSV's split column chooses its evaluation rows instead)"
        )


def _note_unused_splits(train_dataset: str, used: set[str]) -> None:
    """Log the splits of a local Parquet folder that training doesn't use."""
    path = Path(train_dataset).expanduser()
    if not path.is_dir():
        return  # a Hub dataset: listing its splits would need the network
    unused = sorted(set(_parquet_files(path)) - used)
    if unused:
        logger.info(
            f"Splits of {train_dataset} not used: {', '.join(unused)} "
            "(eval_split / --eval-split evaluates on one)"
        )


def _parquet_in(folder: Path) -> list[Path]:
    """The ``.parquet`` files directly in ``folder`` (none if it isn't a folder), sorted."""
    if not folder.is_dir():
        return []
    return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".parquet")


def _parquet_files(path: Path) -> dict[str, list[str]]:
    """The Parquet files of ``path`` (a file, or a folder holding them directly or in
    ``data/``, as a Hub repository does), by split.

    Splits are named as :func:`bioamla.catalogs.huggingface.parquet_split_name` names
    them: by shard name (``train-00000-of-00008.parquet`` → ``train``), else by stem.
    """
    from bioamla.catalogs.huggingface import parquet_split_name

    if path.is_file():
        files = [path]
    else:
        files = _parquet_in(path) or _parquet_in(path / "data")
    splits: dict[str, list[str]] = {}
    for file in files:
        splits.setdefault(parquet_split_name(file.name), []).append(str(file))
    return splits


def _load_parquet_dataset(path: Path, split: str):
    """Load one split of a local Parquet dataset: a file, or a folder of them.

    The rows need an ``audio`` column, or another with an ``Audio`` feature, as a Hub
    audio dataset has (the encoded bytes,
    or an absolute path: a relative one is not resolved against the Parquet file),
    decoded by :func:`decode_example_audio`. A single file is loaded whatever
    its name; a folder gives the files of ``split``.

    Raises:
        TrainingError: If the folder has no such split, the files can't be read, or the
            rows have no ``audio`` column.
    """
    import glob

    from datasets import load_dataset

    splits = _parquet_files(path)
    if path.is_file():
        files = [str(path)]
    elif split in splits:
        files = splits[split]
    else:
        raise TrainingError(
            f"{path} has no Parquet files for the split {split!r}. Its splits: {sorted(splits)}"
        )
    logger.info(f"Loading from {len(files)} Parquet file(s): {path}")
    try:
        # data_files are glob patterns: a folder named "set[1]" must be taken literally.
        patterns = [glob.escape(file) for file in files]
        dataset = load_dataset("parquet", data_files={"train": patterns}, split="train")
    except Exception as e:  # noqa: BLE001 - a file that isn't Parquet, shards that disagree
        reason = " ".join(str(e).split()) or type(e).__name__
        raise TrainingError(f"Could not read the Parquet files of {path}: {reason}") from e
    from datasets import Audio

    has_audio_feature = any(isinstance(f, Audio) for f in dataset.features.values())
    if "audio" not in dataset.column_names and not has_audio_feature:
        raise TrainingError(
            f"The Parquet files of {path} have no 'audio' column and no column with an "
            f"Audio feature. Their columns: {dataset.column_names}"
        )
    logger.info(f"Loaded {len(dataset)} samples from Parquet")
    return dataset


def _load_csv_dataset(train_path: Path, category_label_column: str):
    """Load a metadata-CSV dataset, resolving file/label columns and paths."""
    import pandas as pd

    logger.info(f"Loading from metadata CSV: {train_path}")
    df = pd.read_csv(train_path)

    file_col = None
    for col in ["file", "filepath", "path", "audio", "filename", "file_path", "file_name"]:
        if col in df.columns:
            file_col = col
            break
    if file_col is None:
        raise TrainingError(
            "CSV must have a file column (tried: file, filepath, path, audio, filename, "
            f"file_path, file_name). Found columns: {list(df.columns)}"
        )

    requested = category_label_column
    label_col = None
    # labels (a multi-label CSV) only when no single-label column is there.
    for col in ["label", "category", "class", "species", category_label_column, "labels"]:
        if col in df.columns:
            label_col = col
            break
    if label_col is None:
        raise TrainingError(
            "CSV must have a label column (tried: label, category, class, species, "
            f"{category_label_column}, labels). Found columns: {list(df.columns)}"
        )

    category_label_column = label_col
    csv_dir = train_path.parent

    def resolve_path(p):
        p = Path(p)
        if not p.is_absolute():
            p = csv_dir / p
        return str(p)

    df["audio"] = df[file_col].apply(resolve_path)
    df[category_label_column] = df[label_col]
    if label_col == "labels" and requested != "labels":
        # A multi-label metadata.csv (as pull-dataset writes one): the labels of each
        # clip joined with ";", empty for a clip with no event. Read as text, so a label
        # like "1" or "NA" stays itself. A labels column named with the label-column
        # option is read one label per row, as before.
        raw = pd.read_csv(train_path, usecols=["labels"], dtype=str, keep_default_na=False)
        df[category_label_column] = raw["labels"].apply(
            lambda v: [x.strip() for x in v.split(";") if x.strip()]
        )
        logger.info(f"{train_path}: reading the labels column as multi-label (';'-joined)")

    dataset, used_fixed_split = _dataframe_to_ast_dataset(df, category_label_column)
    if used_fixed_split:
        counts = ", ".join(f"{k}={len(dataset[k])}" for k in dataset)
        logger.info(f"Using fixed split from CSV 'split' column: {counts}")
    else:
        logger.info(f"Loaded {len(dataset)} samples from CSV")
    return dataset, category_label_column


def _load_directory_dataset(
    train_path: Path, train_dataset: str, split: str, category_label_column: str
):
    """Load a folder of class subfolders (``<dir>/<label>/**/*.wav``), or one split into
    split folders (``<dir>/train/<label>/...``, ``<dir>/test/<label>/...``).

    The labels are the class folders' names; audio stays as file paths, decoded by
    :func:`decode_example_audio`. Split folders become a fixed split (as a CSV's
    ``split`` column does), so ``split`` is not used here.
    """
    import pandas as pd

    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

    def audio_files(folder: Path) -> list[Path]:
        return sorted(
            f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in audio_extensions
        )

    subdirs = sorted(d for d in train_path.iterdir() if d.is_dir())
    if subdirs:
        split_dirs = [d for d in subdirs if d.name.lower() in _SPLIT_ALIAS]
        rows = []
        if split_dirs and len(split_dirs) == len(subdirs):
            for split_dir in split_dirs:
                for class_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
                    rows += [{"audio": str(f), "label": class_dir.name, "split": split_dir.name}
                             for f in audio_files(class_dir)]  # fmt: skip
            layout = "split folders"
        else:
            for class_dir in subdirs:
                rows += [{"audio": str(f), "label": class_dir.name} for f in audio_files(class_dir)]
            layout = "class folders"
        if rows:
            df = pd.DataFrame(rows)
            logger.info(f"Loading from {layout}: {train_dataset}")
            logger.info(f"Found classes: {sorted(df['label'].unique())}")
            dataset, _ = _dataframe_to_ast_dataset(df, "label")
            return dataset, "label"
        raise TrainingError(
            f"Directory {train_dataset} has subdirectories but they don't contain audio files. "
            f"Expected structure: {train_dataset}/class_name/*.wav"
        )

    csv_files = list(train_path.glob("*.csv"))
    if csv_files:
        raise TrainingError(
            f"Directory contains CSV files. Please specify the CSV directly: "
            f"--train-dataset {csv_files[0]}"
        )
    raise TrainingError(
        f"Directory {train_dataset} must either have class subdirectories (e.g., bird/, frog/) "
        f"or contain a metadata CSV file or Parquet files."
    )


def _warn_on_failure(what: str, step: Callable[..., object], *args: Any) -> None:
    """Run ``step``, logging (not raising) any failure as "Could not {what}: ..."."""
    try:
        step(*args)
    except Exception as e:  # noqa: BLE001 - bookkeeping must not change the training outcome
        logger.warning(f"Could not {what}: {e}")


def _cleanup_step(what: str, step: Callable[..., object], *args: Any) -> None:
    """Run one post-training cleanup step, logging (not raising) any failure."""
    _warn_on_failure(f"{what} after training", step, *args)


def _free_trainer(trainer: Any) -> None:
    """Release a trainer's accelerator memory and dataloaders (and their workers)."""
    if getattr(trainer, "accelerator", None) is not None:
        trainer.accelerator.free_memory()
    for attr in ("_train_dataloader", "_eval_dataloader"):
        if hasattr(trainer, attr):
            delattr(trainer, attr)


class _Trackers:
    """Fan calls out to the run's experiment trackers; a failing tracker only warns."""

    def __init__(self, trackers: list[ExperimentTracker]) -> None:
        self._trackers = trackers

    def __bool__(self) -> bool:
        return bool(self._trackers)

    def call(self, method: str, *args: Any) -> None:
        for tracker in self._trackers:
            _warn_on_failure(
                f"call {type(tracker).__name__}.{method}", getattr(tracker, method), *args
            )


def _run_trackers(
    tracker: ExperimentTracker | Sequence[ExperimentTracker] | None,
    report_to: str | list[str],
) -> tuple[_Trackers, list[str]]:
    """The run's trackers, and the ``report_to`` list left for transformers.

    MLflow gets one writer: an :class:`~bioamla.ml.trackers.MLflowTracker`. When
    ``report_to`` asks for MLflow (by name, or ``"all"`` with MLflow installed) and
    the caller didn't pass one, one is added; either way ``"mlflow"`` is removed from
    transformers' list. transformers' own MLflow callback would log the same metrics
    a second time, and it marks a run it started FINISHED even when training was
    cancelled.
    """
    from bioamla.ml.trackers import MLflowTracker

    if tracker is None:
        trackers: list[ExperimentTracker] = []
    elif isinstance(tracker, Sequence):
        trackers = list(tracker)
    else:
        trackers = [tracker]

    names = report_to if isinstance(report_to, list) else [report_to]
    if "all" in names:
        from transformers.integrations import get_available_reporting_integrations

        names = get_available_reporting_integrations()
    names = [n for n in names if n != "none"]

    has_mlflow_tracker = any(isinstance(t, MLflowTracker) for t in trackers)
    if "mlflow" in names and not has_mlflow_tracker:
        trackers.append(MLflowTracker())
    if "mlflow" in names or has_mlflow_tracker:
        names = [n for n in names if n != "mlflow"]
    return _Trackers(trackers), names or ["none"]


# Timing counters transformers adds to evaluation metrics; not model metrics.
_EVAL_BOOKKEEPING = {"eval_runtime", "eval_samples_per_second", "eval_steps_per_second"}


def _progress_callback(
    on_progress: OnTrainProgress | None,
    should_stop: ShouldStop | None,
    run_id: str | None = None,
    started: float | None = None,
    on_metrics: Callable[[int, dict[str, float]], None] | None = None,
) -> Any:
    """Build the ``TrainerCallback`` behind ``train_ast``'s progress and cancel hooks.

    It also logs each progress report at DEBUG, with the run's structured fields
    (``run_id``, step as ``index``/``total``, ``epoch``, ``elapsed_s``).
    """
    from transformers import TrainerCallback

    if started is None:
        started = time.monotonic()

    class _ProgressCallback(TrainerCallback):
        def __init__(self) -> None:
            self.cancelled = False
            self.loss: float | None = None
            self.eval_metrics: dict[str, float] = {}

        def _report(self, state) -> None:
            if not state.is_world_process_zero:
                return
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Training step %d/%d (epoch %.2f, loss %s)",
                    state.global_step,
                    state.max_steps,
                    float(state.epoch or 0.0),
                    self.loss,
                    **log_fields(
                        operation="train",
                        run_id=run_id,
                        index=state.global_step,
                        total=state.max_steps,
                        epoch=round(float(state.epoch or 0.0), 4),
                        elapsed_s=round(time.monotonic() - started, 3),
                    ),
                )
            if on_progress is not None:
                on_progress(
                    TrainProgress(
                        step=state.global_step,
                        total_steps=state.max_steps,
                        epoch=float(state.epoch or 0.0),
                        loss=self.loss,
                        eval_metrics=dict(self.eval_metrics),
                    )
                )

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and on_metrics is not None and state.is_world_process_zero:
                numeric = {
                    k: float(v)
                    for k, v in logs.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if numeric:
                    on_metrics(state.global_step, numeric)
            # Loss is logged after on_step_end, so report again with the fresh value.
            if logs and "loss" in logs:
                self.loss = float(logs["loss"])
                self._report(state)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics:
                self.eval_metrics = {
                    k: float(v)
                    for k, v in metrics.items()
                    if k.startswith("eval_")
                    and k not in _EVAL_BOOKKEEPING
                    and isinstance(v, (int, float))
                }
            self._report(state)

        def _stop_now(self, control) -> None:
            # transformers' flow callback (which runs first) may have scheduled an
            # evaluation and checkpoint for this step or epoch end; a cancelled run
            # skips both.
            control.should_training_stop = True
            control.should_evaluate = False
            control.should_save = False

        def on_step_end(self, args, state, control, **kwargs):
            self._report(state)
            if (
                not self.cancelled
                and should_stop is not None
                and state.global_step < state.max_steps  # a finished run is kept
                and should_stop()
            ):
                self.cancelled = True
            if self.cancelled:
                self._stop_now(control)
            return control

        def on_epoch_end(self, args, state, control, **kwargs):
            if self.cancelled:
                self._stop_now(control)
            return control

    return _ProgressCallback()


def train_ast(
    *,
    train_dataset: str,
    training_dir: str = ".",
    base_model: str = DEFAULT_BASE_MODEL,
    split: str = "train",
    eval_split: str | None = None,
    category_label_column: str = "category",
    audio_column: str | None = None,
    event_column: str | None = None,
    multi_label: bool | None = None,
    learning_rate: float = 5.0e-5,
    num_train_epochs: int = 1,
    per_device_train_batch_size: int = 8,
    eval_strategy: str = "epoch",
    save_strategy: str = "epoch",
    eval_steps: int = 1,
    save_steps: int = 1,
    load_best_model_at_end: bool = True,
    metric_for_best_model: str = "accuracy",
    logging_strategy: str = "steps",
    logging_steps: int = 100,
    report_to: str | list[str] = "tensorboard",
    fp16: bool = False,
    bf16: bool = False,
    gradient_accumulation_steps: int = 1,
    dataloader_num_workers: int = 4,
    torch_compile: bool = False,
    finetune_mode: str = "full",
    push_to_hub: bool = False,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str | None = None,
    mlflow_run_name: str | None = None,
    augmentation: WaveformAugmentationConfig | None = None,
    augment_multiplier: int = 1,
    on_progress: OnTrainProgress | None = None,
    should_stop: ShouldStop | None = None,
    tracker: ExperimentTracker | Sequence[ExperimentTracker] | None = None,
) -> TrainResult:
    r"""Fine-tune an AST model on a custom dataset.

    The remaining keyword arguments mirror ``transformers.TrainingArguments``
    (learning rate, batch size, eval/save strategy, fp16/bf16, etc.).

    Args:
        train_dataset: A HuggingFace dataset id (``"bioamla/scp-frogs"`` or
            ``"samuelstevens/BirdSet:HSN"``), a local metadata CSV (with file and
            label columns), a directory of class-named subdirectories, or a Parquet file
            or a folder of them (a downloaded Hub dataset: rows with an ``audio``
            column, the split taken from shard names like
            ``train-00000-of-00008.parquet``).
        training_dir: Output root; the best model is written to
            ``{training_dir}/best_model``, runs to ``/runs``, logs to ``/logs``.
        base_model: Pretrained AST checkpoint to fine-tune.
        split: Split to use for single-split HuggingFace datasets.
        eval_split: A split of the same HuggingFace dataset or Parquet folder to
            evaluate on (e.g. ``"test"`` or ``"validation"``). Without it, 20% of
            ``split`` is held out, stratified by label. A dataset with fixed splits
            (a CSV's ``split`` column, or split folders) evaluates on its own test
            or validation split, so it can't take this.
        category_label_column: Label column name for HF/CSV datasets.
        audio_column: The column holding the audio, for a Hugging Face dataset or
            Parquet files whose audio column isn't ``audio``. Without it, the column with
            an ``Audio`` feature is used.
        event_column: A column of ``[start, end]`` pairs (seconds) marking where the
            sounds are in each recording, such as BirdSet's ``detected_events``. The model
            then hears a window centred on an event instead of the start of the file: a
            random event each time a training row is read, the first event for
            evaluation. Rows with no events use the start.
        multi_label: Train a multi-label model: the label column holds a list of labels
            per row (empty for no event), the model scores each class on its own
            (sigmoid, binary cross-entropy), and evaluation reports cmAP and AUROC; the
            best checkpoint is chosen by cmAP when ``metric_for_best_model`` is left at
            ``"accuracy"``. ``None`` (the default) turns it on when the label column holds
            lists.
        augmentation: On-the-fly training augmentation; ``None`` disables it.
        augment_multiplier: Repeat the training split N times (with augmentation)
            to enlarge it; ``1`` means no duplication.
        on_progress: Called with a :class:`~bioamla.ml.TrainProgress` after each
            optimizer step and each evaluation.
        should_stop: Polled between the preprocessing phases (loading the
            dataset, mapping labels, filtering, normalization statistics, loading
            the model and metrics) and after each optimizer step except the
            last. When it returns True the run stops there, without the pending
            evaluation or checkpoint and without saving ``best_model``, shuts
            down its workers, and raises
            :class:`~bioamla.exceptions.TrainingCancelled`. A phase already
            under way (e.g. a download) finishes first. The hooks assume a
            single training process, which is how bioamla runs ``train_ast``.
        tracker: One or more :class:`~bioamla.protocols.ExperimentTracker`\ s
            (e.g. :class:`~bioamla.ml.trackers.MLflowTracker`) that receive the
            run's parameters, every logged metric, the ``bioamla_run.json``
            summary written next to the best model, and the final status
            (finished, cancelled or failed). ``report_to`` still drives
            transformers' own reporting, except MLflow: with ``"mlflow"`` in it
            (or ``"all"`` with MLflow installed), an ``MLflowTracker`` is added and
            is the run's only MLflow writer, so the run ends with the real status.

    Returns:
        A :class:`~bioamla.ml.ast_service.TrainResult` with the best-model path,
        epoch count, and final eval accuracy/loss when available.

    Raises:
        TrainingError: On an unusable dataset/params or an empty training set.
        TrainingCancelled: If ``should_stop`` returned True.
    """
    import os

    import numpy as np
    import torch
    from transformers import (
        ASTConfig,
        ASTFeatureExtractor,
        ASTForAudioClassification,
        Trainer,
        TrainingArguments,
    )

    from bioamla.datasets.augmentation import (
        create_augmentation_pipeline,
        describe_augmentation_pipeline,
    )
    from datasets import Audio, Dataset, DatasetDict

    run_id = uuid.uuid4().hex[:12]
    started = time.monotonic()

    if augmentation is not None:
        _validate_augmentation(augmentation)

    output_dir = training_dir + "/runs"
    best_model_path = training_dir + "/best_model"

    # TensorBoard log location. transformers deprecated the ``logging_dir``
    # TrainingArguments kwarg (removed in v5.2) in favor of this env var, which
    # its TensorBoardCallback reads at init — set it instead of passing the kwarg.
    os.environ["TENSORBOARD_LOGGING_DIR"] = training_dir + "/logs"

    if mlflow_tracking_uri or mlflow_experiment_name:
        try:
            import mlflow

            if mlflow_tracking_uri:
                mlflow.set_tracking_uri(mlflow_tracking_uri)
                logger.info(f"MLflow tracking URI: {mlflow_tracking_uri}")
            if mlflow_experiment_name:
                mlflow.set_experiment(mlflow_experiment_name)
                logger.info(f"MLflow experiment: {mlflow_experiment_name}")
            if isinstance(report_to, str) and "mlflow" not in report_to:
                report_to = f"{report_to},mlflow" if report_to else "mlflow"
            logger.info(f"MLflow integration enabled, reporting to: {report_to}")
        except ImportError:
            logger.warning(
                "MLflow not installed. Install with 'pip install mlflow' to enable tracking."
            )

    if isinstance(report_to, str) and "," in report_to:
        report_to = [r.strip() for r in report_to.split(",")]
    trackers, report_to = _run_trackers(tracker, report_to)

    def _check_stop(phase: str) -> None:
        if should_stop is not None and should_stop():
            raise TrainingCancelled(f"Training cancelled before {phase}")

    _check_stop("loading the dataset")
    label_column_option = category_label_column
    dataset, category_label_column = _load_train_dataset(
        train_dataset, split, category_label_column
    )
    if eval_split is not None:
        dataset = _with_eval_split(dataset, train_dataset, split, eval_split, label_column_option)
    dataset = _use_audio_column(dataset, audio_column, category_label_column, train_dataset)
    if event_column is not None:
        _check_event_column(dataset, event_column)
    trained_split = split
    if isinstance(dataset, DatasetDict) and "train" not in dataset:
        # Fixed splits without a train split, as from a folder pulled with --split test.
        if len(dataset) != 1:
            raise TrainingError(
                f"{train_dataset} has the splits {', '.join(sorted(dataset))} and none called "
                "train, so there is nothing to train on. Rename one of them to train in the "
                "split column (or split folders), or drop the split column to train on every "
                "row with 20% held out"
            )
        (trained_split,) = dataset
        logger.warning(
            f"{train_dataset} has no train split, only {trained_split!r}: training on it, "
            "with 20% held out for evaluation"
        )
        dataset = dataset[trained_split]
    fixed_eval = "test"
    if isinstance(dataset, DatasetDict) and "test" not in dataset and "validation" in dataset:
        # Fixed splits with only a validation split: evaluate on it.
        dataset["test"] = dataset.pop("validation")
        fixed_eval = "validation"

    first_split = dataset if isinstance(dataset, Dataset) else next(iter(dataset.values()))
    listed = _is_list_feature(first_split.features.get(category_label_column))
    if multi_label is None:
        multi_label = listed
        if listed:
            logger.info(
                f"The label column {category_label_column!r} holds a list per row: training "
                "a multi-label model"
            )
    elif multi_label and category_label_column not in first_split.column_names:
        raise TrainingError(
            f"The dataset has no label column {category_label_column!r}. "
            f"Its columns: {first_split.column_names}"
        )
    elif multi_label and not listed:
        raise TrainingError(
            f"multi_label (--multi-label) needs a label column holding a list of labels per "
            f"row; {category_label_column!r} holds one label per row"
        )
    if multi_label:
        class_names, label_to_id = _multi_label_ids(dataset, category_label_column)
    else:
        class_names, label_to_id = _label_ids(dataset, category_label_column)
    num_labels = len(class_names)

    _check_stop("mapping labels")

    def with_label_ids(split: Dataset) -> Dataset:
        # A new column next to the table instead of a map(), which would write every
        # row again, audio bytes included, into the datasets cache.
        if multi_label:
            ids = [_multi_hot(row, label_to_id, num_labels) for row in split[category_label_column]]
        else:
            ids = [label_to_id[value] for value in split[category_label_column]]
        return split.remove_columns(category_label_column).add_column("labels", ids)

    if isinstance(dataset, DatasetDict):
        dataset = DatasetDict({name: with_label_ids(part) for name, part in dataset.items()})
    else:
        dataset = with_label_ids(dataset)

    # Audio is decoded by bioamla (decode_example_audio), not by datasets: its audio
    # feature goes through torchcodec, which works only with some FFmpeg versions.
    # Local datasets hold plain paths; a Hub dataset's audio feature is left undecoded.
    first = dataset[next(iter(dataset))] if isinstance(dataset, DatasetDict) else dataset
    if isinstance(first.features.get("audio"), Audio):
        dataset = dataset.cast_column("audio", Audio(decode=False))

    _check_stop("loading the feature extractor")
    pretrained_model = base_model
    feature_extractor = ASTFeatureExtractor.from_pretrained(pretrained_model)
    model_input_name = feature_extractor.model_input_names[0]

    # Only the start of each recording reaches the model, so only that much is decoded.
    window = model_input_seconds(feature_extractor)
    heard = window - _WINDOW_MARGIN_SECONDS  # what the model hears, without the margin
    preprocess_audio = BatchPreprocessor(
        feature_extractor, max_seconds=window, event_column=event_column, heard_seconds=heard
    )

    label2id = {name: idx for idx, name in enumerate(class_names)}

    if isinstance(dataset, Dataset):
        dataset = _split_off_eval(dataset, num_labels, stratify=not multi_label)
        evaluated_on = None
        hint = ""
        if _has_named_splits(train_dataset):
            hint = (
                " To evaluate on one of the dataset's own splits, pass eval_split (--eval-split)."
            )
        logger.info(
            f"Training on {len(dataset['train'])} rows of split {trained_split!r}, evaluating on "
            f"{len(dataset['test'])} held out from it (20%).{hint}"
        )
        _note_unused_splits(train_dataset, {split})
    elif isinstance(dataset, DatasetDict) and "test" not in dataset:
        dataset = _split_off_eval(dataset["train"], num_labels, stratify=not multi_label)
        evaluated_on = None
        logger.info(
            f"Training on {len(dataset['train'])} rows of the 'train' split, evaluating "
            f"on {len(dataset['test'])} held out from it (20%)"
        )
    else:
        evaluated_on = eval_split or fixed_eval
        logger.info(
            f"Training on {len(dataset['train'])} rows, evaluating on "
            f"{len(dataset['test'])} rows of split {evaluated_on!r}"
        )
        if eval_split is not None:
            _note_unused_splits(train_dataset, {split, eval_split})

    train_rows, eval_rows = len(dataset["train"]), len(dataset["test"])
    augment = augmentation is not None

    # Multiply training dataset if requested.
    if (
        augment
        and augment_multiplier > 1
        and isinstance(dataset, DatasetDict)
        and "train" in dataset
    ):
        from datasets import concatenate_datasets

        original_train = dataset["train"]
        logger.info(
            f"Multiplying training dataset by {augment_multiplier}x "
            f"(original: {len(original_train)} samples)"
        )
        dataset["train"] = concatenate_datasets([original_train] * augment_multiplier)
        logger.info(f"New training dataset size: {len(dataset['train'])} samples")

    if augment:
        audio_augmentations = create_augmentation_pipeline(augmentation)
        descriptions = describe_augmentation_pipeline(audio_augmentations)
        logger.info(
            "Audio augmentations enabled: %d transform(s) "
            "(pipeline p=%s, shuffle=%s, multiplier=%dx)",
            len(descriptions),
            augmentation.pipeline_probability,
            augmentation.shuffle,
            augment_multiplier,
        )
        for description in descriptions:
            logger.info("  - %s", description)
    else:
        audio_augmentations = None
        logger.info("Audio augmentations disabled")

    # Speeding audio up (time stretch rate > 1) pulls later audio into the window.
    stretch = augmentation.time_stretch_max if augment and augmentation.time_stretch else 1.0
    preprocess_audio_with_transforms = BatchPreprocessor(
        feature_extractor,
        audio_augmentations,
        max_seconds=window * max(1.0, stretch),
        event_column=event_column,
        random_event=True,
        heard_seconds=heard * max(1.0, stretch),
    )

    dataset = dataset.rename_column("audio", "input_values")

    def is_valid_audio(example):
        try:
            # Is the part training reads decodable, and long enough for one analysis frame?
            span = window * max(1.0, stretch)
            events = example[event_column] if event_column else None
            wave = decode_example_audio(
                example["input_values"], rate, span, event_window_start(events, heard)
            )
            return len(wave) >= _FALLBACK_FRAME_SAMPLES * rate // 16000
        except DependencyError:
            raise  # e.g. no ffmpeg for MP3: say so instead of dropping every file
        except Exception:  # noqa: BLE001 - any unreadable file is filtered out
            return False

    rate = feature_extractor.sampling_rate
    _check_stop("filtering corrupted audio")
    logger.info("Filtering out corrupted audio files...")
    # Checked on threads, not a datasets pool: that forks this torch-live process,
    # which a forked child can deadlock in (#318, #326). soundfile releases the
    # GIL, so threads keep the speed on a large set.
    threads = min(max(dataloader_num_workers, 1), 8)

    def valid_rows(split: Dataset) -> list[int]:
        # A chunk at a time: pool.map would submit the whole split up front, and a
        # Hub dataset's rows carry the audio bytes.
        rows, chunk = iter(split), 16 * threads
        with ThreadPoolExecutor(max_workers=threads) as pool:
            flags: list[bool] = []
            while batch := list(islice(rows, chunk)):
                flags.extend(pool.map(is_valid_audio, batch))
        return [i for i, ok in enumerate(flags) if ok]

    if isinstance(dataset, DatasetDict):
        for split_name in dataset.keys():
            rows = valid_rows(dataset[split_name])
            removed = len(dataset[split_name]) - len(rows)
            if removed > 0:
                dataset[split_name] = dataset[split_name].select(rows)
                logger.info(f"  Removed {removed} corrupted files from {split_name} split")
    else:
        rows = valid_rows(dataset)
        removed = len(dataset) - len(rows)
        if removed > 0:
            dataset = dataset.select(rows)
            logger.info(f"  Removed {removed} corrupted files")

    feature_extractor.do_normalize = False

    if isinstance(dataset, DatasetDict) and "train" in dataset:
        train_dataset_for_norm = dataset["train"]
        if len(train_dataset_for_norm) == 0:
            raise TrainingError("No valid audio samples found in training dataset after filtering")

        def compute_stats(batch):
            values = preprocess_audio(batch)[model_input_name]
            means = [float(torch.mean(values[i])) for i in range(values.shape[0])]
            stds = [float(torch.std(values[i])) for i in range(values.shape[0])]
            return {"_mean": means, "_std": stds}

        _check_stop("computing normalization statistics")
        logger.info("Calculating dataset normalization statistics...")
        stats_dataset = train_dataset_for_norm.map(
            compute_stats,
            batched=True,
            batch_size=32,
            # In-process: compute_stats runs the feature extractor (torch), and
            # datasets forks its workers. torch's thread pool isn't fork-safe once
            # the parent has used it, so forked workers deadlock in their first
            # torch op (on Linux; macOS spawns). torch's own dataloader workers
            # avoid that by calling set_num_threads(1) before any op; here the
            # parent's intra-op threads do the work instead, with no fork.
            num_proc=None,
            remove_columns=train_dataset_for_norm.column_names,
        )
        all_means = stats_dataset["_mean"]
        all_stds = stats_dataset["_std"]

        if not all_means:
            raise TrainingError("No valid audio samples found in training dataset")

        feature_extractor.mean = float(np.mean(all_means))
        feature_extractor.std = float(np.mean(all_stds))
    else:
        raise TrainingError("Expected DatasetDict with 'train' split")

    feature_extractor.do_normalize = True
    logger.info(f"Calculated mean and std: {feature_extractor.mean} {feature_extractor.std}")

    # The columns the transforms read: with the Trainer keeping every column for the event
    # column, converting the rest (BirdSet has 29) for each batch would be wasted work.
    read = ["input_values", "labels"] + ([event_column] if event_column else [])
    if isinstance(dataset, DatasetDict):
        if "train" in dataset:
            dataset["train"].set_transform(
                preprocess_audio_with_transforms, columns=read, output_all_columns=False
            )
        if "test" in dataset:
            dataset["test"].set_transform(preprocess_audio, columns=read, output_all_columns=False)
    else:
        raise TrainingError("Expected DatasetDict for transform application")

    _check_stop("loading the model")
    config = ASTConfig.from_pretrained(pretrained_model)
    config.num_labels = num_labels
    config.label2id = label2id
    config.id2label = {v: k for k, v in label2id.items()}
    if multi_label:
        # Sigmoid scores and binary cross-entropy, one decision per class.
        config.problem_type = "multi_label_classification"

    # ``ignore_mismatched_sizes`` lets the classifier head be resized from the base
    # model's label count to ours (the head is reinitialized; the encoder weights are
    # loaded via transformers' AST checkpoint key-conversion — needs transformers
    # >= 5.10.2). No explicit init_weights() call: it's a no-op here and only obscures
    # that the pretrained encoder is in fact loaded.
    model = ASTForAudioClassification.from_pretrained(
        pretrained_model, config=config, ignore_mismatched_sizes=True
    )

    if finetune_mode == "feature-extraction":
        logger.info("Feature extraction mode: freezing base model, training classifier head only")
        for param in model.audio_spectrogram_transformer.parameters():
            param.requires_grad = False
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(
            f"  Trainable parameters: {trainable_params:,} / {total_params:,} "
            f"({100 * trainable_params / total_params:.2f}%)"
        )
    else:
        logger.info("Full finetune mode: training all model layers")

    if multi_label and metric_for_best_model == "accuracy":
        # Exact-match accuracy is a weak signal when most clips have no label (predicting
        # nothing already scores the share of empty clips): pick checkpoints by cmAP.
        logger.info("Multi-label: choosing the best checkpoint by cmap instead of accuracy")
        metric_for_best_model = "cmap"
    training_args = TrainingArguments(
        # The Trainer drops the dataset columns the model doesn't take before batches reach
        # the transform; the event column has to get there to place each window. The
        # transform hands the model only its inputs, so nothing else leaks through.
        remove_unused_columns=event_column is None,
        output_dir=output_dir,
        report_to=report_to,
        learning_rate=learning_rate,
        push_to_hub=push_to_hub,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        eval_steps=eval_steps,
        save_steps=save_steps,
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        logging_strategy=logging_strategy,
        logging_steps=logging_steps,
        fp16=fp16,
        bf16=bf16,
        gradient_accumulation_steps=gradient_accumulation_steps,
        # The workers are forked, torch's default. That is safe where our own
        # forks (datasets pools) were not: torch's worker loop sets one thread
        # before any op, so a child never enters the inherited pool. Spawning
        # them instead costs a re-import of torch per worker per epoch (the
        # loaders are rebuilt each epoch), measured at 7 s -> 45 s for a
        # one-epoch smoke run. Python 3.12+ still warns about the fork.
        dataloader_num_workers=dataloader_num_workers,
        dataloader_persistent_workers=False,  # Prevent hang on exit
        torch_compile=torch_compile,
        run_name=mlflow_run_name,
    )

    # Computed here with scikit-learn: evaluate.load() fetched each metric's script
    # from the Hugging Face Hub, so training needed the network and failed without it.
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    average = "macro" if config.num_labels > 2 else "binary"

    def compute_metrics(eval_pred) -> dict[str, float]:
        if multi_label:
            return multi_label_metrics(eval_pred.predictions, eval_pred.label_ids)
        references = eval_pred.label_ids
        predictions = np.argmax(eval_pred.predictions, axis=1)
        # zero_division=0: a class with no predictions scores 0 rather than warning,
        # which happens on the tiny eval sets of a smoke test.
        scores = {"average": average, "zero_division": 0}
        return {
            "accuracy": float(accuracy_score(references, predictions)),
            "precision": float(precision_score(references, predictions, **scores)),
            "recall": float(recall_score(references, predictions, **scores)),
            "f1": float(f1_score(references, predictions, **scores)),
        }

    if isinstance(dataset, DatasetDict):
        train_data = dataset.get("train")
        eval_data = dataset.get("test")
    else:
        raise TrainingError("Expected DatasetDict for trainer setup")

    _check_stop("training")
    progress = _progress_callback(
        on_progress,
        should_stop,
        run_id,
        started,
        on_metrics=(lambda step, metrics: trackers.call("log_metrics", step, metrics))
        if trackers
        else None,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        compute_metrics=compute_metrics,
        callbacks=[progress],
        # Saved with the model, its checkpoints and a Hub push: the feature settings
        # and the training set's mean and std, so inference prepares audio the same way.
        processing_class=feature_extractor,
    )

    import multiprocessing

    # Child processes that exist before training aren't ours to terminate.
    children_before = set(multiprocessing.active_children())
    run_params = {
        "run_id": run_id,
        "train_dataset": train_dataset,
        "base_model": base_model,
        "finetune_mode": finetune_mode,
        "learning_rate": learning_rate,
        "epochs": num_train_epochs,
        "batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "augment_multiplier": augment_multiplier,
        "augmentation": asdict(augmentation) if augmentation is not None else None,
        "labels": list(class_names),
    }
    trackers.call("start_run", mlflow_run_name or f"bioamla-{run_id}", run_params)

    final_accuracy = None
    final_loss = None
    final_cmap = None
    cancelled = False
    status: RunStatus = "failed"  # unless training and saving complete
    # The start and end records bracket the same try block, so every run that logs
    # "started" also logs its status. Preprocessing failures and cancellations raise
    # before either.
    logger.info("Training run %s started", run_id, **log_fields(operation="train", run_id=run_id))
    try:
        trainer.train()
        cancelled = progress.cancelled

        if cancelled:
            status = "cancelled"
        else:
            Path(best_model_path).mkdir(parents=True, exist_ok=True)
            trainer.save_model(best_model_path)  # with the feature extractor

            # Pull final eval metrics from the trainer's log history (no extra eval pass):
            # the saved model's evaluation when the best checkpoint was loaded at the end,
            # otherwise the last one.
            history = list(trainer.state.log_history)
            best_step = _checkpoint_step(getattr(trainer.state, "best_model_checkpoint", None))
            if load_best_model_at_end and best_step is not None:
                at_best = [e for e in history if e.get("step") == best_step and "eval_loss" in e]
                if not at_best:
                    logger.warning(
                        f"No evaluation logged at the best checkpoint's step {best_step}; "
                        "reporting the last evaluation instead"
                    )
                history = at_best or history
            for entry in reversed(history):
                if final_accuracy is None and "eval_accuracy" in entry:
                    final_accuracy = float(entry["eval_accuracy"])
                if final_loss is None and "eval_loss" in entry:
                    final_loss = float(entry["eval_loss"])
                if final_cmap is None and "eval_cmap" in entry:
                    final_cmap = float(entry["eval_cmap"])
                if final_accuracy is not None and final_loss is not None:
                    break
            status = "finished"
            # The model is saved, so the run has finished; a failed summary write
            # only warns.
            summary_path = Path(best_model_path) / "bioamla_run.json"
            summary = {
                "run_id": run_id,
                "params": run_params,
                "result": {
                    "final_accuracy": final_accuracy,
                    "final_loss": final_loss,
                    "final_cmap": final_cmap,
                },
            }
            try:
                summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
            except OSError as e:
                logger.warning(f"Could not write {summary_path}: {e}")
            else:
                trackers.call("log_artifact", str(summary_path))
    finally:
        # Cleanup to prevent hanging from dataloader workers, whether the run
        # finished, was cancelled, or failed. Each step is guarded so one
        # failure neither skips the rest nor replaces the training error.
        def _stop_workers() -> None:
            for child in set(multiprocessing.active_children()) - children_before:
                child.terminate()
                child.join(timeout=1)

        _cleanup_step("free trainer resources", _free_trainer, trainer)
        del trainer
        del model
        if torch.cuda.is_available():
            _cleanup_step("empty the CUDA cache", torch.cuda.empty_cache)
        trackers.call("end_run", status)
        import gc

        _cleanup_step("collect garbage", gc.collect)
        _cleanup_step("stop dataloader workers", _stop_workers)

        (logger.error if status == "failed" else logger.info)(
            "Training run %s %s",
            run_id,
            status,
            **log_fields(
                operation="train",
                run_id=run_id,
                status=status,
                elapsed_s=round(time.monotonic() - started, 3),
            ),
        )

    if cancelled:
        raise TrainingCancelled("Training cancelled; no model was saved")

    return TrainResult(
        run_id=run_id,
        model_path=best_model_path,
        epochs=num_train_epochs,
        final_accuracy=final_accuracy,
        final_loss=final_loss,
        final_cmap=final_cmap,
        train_rows=train_rows,
        eval_rows=eval_rows,
        eval_split=evaluated_on,
    )
