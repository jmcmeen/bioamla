"""HuggingFace Hub model and dataset publishing, dataset pulling, and cache mgmt.

Push local model/dataset folders to the HuggingFace Hub, pull a Hub audio
dataset down into the local labeled-folder + ``metadata.csv`` layout the rest of
the pipeline (partition/stats/``ast train``) consumes, and inspect/purge the
local HF cache that repeat pulls/loads populate. ``huggingface_hub`` and
``datasets`` (the ``ml`` extra) are imported lazily, so importing this module
stays light.

Upload/download failures raise :class:`~bioamla.exceptions.CatalogError`; a
missing path or unusable dataset raises :class:`~bioamla.exceptions.InvalidInputError`.
"""

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from bioamla._extras import import_extra
from bioamla.catalogs._models import CachedRepo, PullResult, PurgeResult, PushResult
from bioamla.exceptions import CatalogError, InvalidInputError

logger = logging.getLogger(__name__)

# Column names to probe for a label when the dataset has no ClassLabel feature,
# in descending preference.
_LABEL_COLUMN_CANDIDATES = ("label", "category", "class", "species", "common_name", "target")

# Per-row provenance a pull carries into metadata.csv, under the names bioamla's license
# tooling reads: each output column, and the dataset column names it is taken from
# (compared case-insensitively, first match wins).
_PROVENANCE_COLUMNS = {
    "license": ("license", "licence", "attr_lic", "license_url"),
    "attribution": ("attribution", "attr_id", "recordist", "author", "artist", "creator"),
    "attr_url": ("attr_url", "url", "source_url"),
    "source": ("source", "collection"),
}


# A Hub Parquet shard: ``train-00000-of-00008.parquet`` belongs to the split ``train``
# (older uploads add a hash: ``train-00000-of-00001-a1b2c3d4.parquet``).
_PARQUET_SHARD = re.compile(r"^(?P<split>.+)-\d+-of-\d+(-[0-9a-f]+)?$")


#: A Parquet copy of BirdSet (the official ``DBD-research-group/BirdSet`` loads through
#: a dataset script), one folder per subset.
BIRDSET_PARQUET_REPO = "samuelstevens/BirdSet"
BIRDSET_SUBSETS = ("HSN", "NBP", "NES", "PER", "POW", "SNE", "SSW", "UHH", "XCL", "XCM")


def parquet_split_name(filename: str) -> str:
    """The split a Parquet file of a Hub dataset belongs to, from its name.

    A shard name gives its split (``train-00000-of-00008.parquet`` → ``train``,
    ``HSN/test_5s-00001-of-00004.parquet`` → ``test_5s``); any other file is its own
    split, named by its stem (``train.parquet`` → ``train``).
    """
    stem = Path(filename).stem
    shard = _PARQUET_SHARD.match(stem)
    return shard["split"] if shard else stem


def _subset_folder_files(
    repo_id: str, folder: str, split: str | None, names: list[str] | None = None
) -> dict[str, list[str]]:
    """The Parquet files in ``folder`` of the dataset repo ``repo_id``, by split: all its
    splits, or only those ``split`` names (a split, or a ``datasets`` split expression
    such as ``train[:100]`` or ``train+test``). Empty when the repo has no such folder
    of Parquet files.

    Raises:
        CatalogError: If the folder has Parquet files, but none for a split asked for.
    """
    prefix = folder.strip("/") + "/"
    splits: dict[str, list[str]] = {}
    if names is None:
        names = _get_hf_api().list_repo_files(repo_id, repo_type="dataset")
    for name in sorted(names):
        if name.startswith(prefix) and "/" not in name[len(prefix) :] and name.endswith(".parquet"):
            splits.setdefault(parquet_split_name(name), []).append(name)
    if split is None or not splits:
        return splits
    wanted = [part.split("[")[0].strip() for part in split.split("+")]
    missing = [name for name in wanted if name not in splits]
    if missing:
        raise CatalogError(
            f"{repo_id} has no split {missing[0]!r} in its folder {folder!r}. "
            f"Its splits: {sorted(splits)}"
        )
    return {name: splits[name] for name in wanted}


# Audio files datasets' audiofolder builder reads.
_AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".aiff")


def _subset_folder_audio(names: list[str], folder: str) -> list[str]:
    """The audio files under ``folder`` (at any depth) among a repo's file ``names``."""
    prefix = folder.strip("/") + "/"
    return sorted(n for n in names if n.startswith(prefix) and n.lower().endswith(_AUDIO_SUFFIXES))


def load_hub_dataset(repo_id: str, config: str | None = None, *, split: str | None = None) -> Any:
    """``datasets.load_dataset`` for a Hub dataset, where ``config`` may also name a
    folder of the repository.

    Many Parquet repositories keep their subsets as folders and declare no configs
    (``samuelstevens/BirdSet`` has ``HSN/train-*.parquet``, ``HSN/test-*.parquet``, ...).
    When the repo has no config named ``config``, the Parquet files in its folder of
    that name are loaded instead: only those of ``split`` when one is given, so the
    other splits are not downloaded. A folder of audio files instead (as
    ``AnuraSet/AnuraSet_v2.0.0_raw`` keeps one per recording site) is loaded with
    ``datasets``' audiofolder builder, downloading only that folder; its labels come
    from its subfolders' names, if it has any.

    Args:
        repo_id: The dataset's Hub ID.
        config: A config (subset) of the dataset, or a folder of the repository.
        split: The split to load; every split when omitted.

    Returns:
        A ``datasets.Dataset`` (one split) or ``DatasetDict`` (every split).

    Raises:
        CatalogError: If ``config`` is a folder that has no such split, or the
            repository loads through a dataset script, which ``datasets`` no longer runs.
        Exception: Whatever else ``datasets`` raises for a dataset it can't load.
    """
    load_dataset = import_extra("datasets", "ml").load_dataset
    try:
        return load_dataset(repo_id, config, split=split)
    except RuntimeError as e:
        # "Dataset scripts are no longer supported, but found BirdSet.py"
        if "scripts are no longer supported" not in str(e):
            raise
        mirror = (
            f" ({BIRDSET_PARQUET_REPO} has BirdSet's subsets, e.g. {BIRDSET_PARQUET_REPO}:HSN)"
            if "birdset" in repo_id.lower()
            else ""
        )
        raise CatalogError(
            f"{repo_id} loads through a dataset script, which the datasets library no longer "
            f"runs. Use a Parquet copy of the dataset{mirror}"
        ) from e
    except ValueError as e:
        # "BuilderConfig 'HSN' not found. Available: ['default']"
        if config is None or "BuilderConfig" not in str(e):
            raise
        names = _get_hf_api().list_repo_files(repo_id, repo_type="dataset")
        data_files = _subset_folder_files(repo_id, config, split, names)
        if data_files:
            logger.info(f"{repo_id} has no config {config!r}; loading its folder {config}/")
            return load_dataset(repo_id, data_files=data_files, split=split)
        audio = _subset_folder_audio(names, config)
        if not audio:
            raise
        # A folder of audio files (one per site, say), read with the audiofolder builder
        # by name: left to choose, datasets picks the builder by the folder's most common
        # file type, which may be the selection tables beside the recordings. Only these
        # files are downloaded (all of them, even for a sliced split).
        logger.info(f"{repo_id} has no config {config!r}; loading the audio in {config}/")
        files = [f"hf://datasets/{repo_id}/{name}" for name in audio]
        return load_dataset("audiofolder", data_files={"train": files}, split=split)


def _get_folder_size(path: str, limit: int | None = None) -> int:
    """Calculate the total size of a folder in bytes (optionally short-circuiting)."""
    total_size = 0
    for p in Path(path).glob("**/*"):
        if p.is_file():
            total_size += p.stat().st_size
            if limit is not None and total_size > limit:
                return total_size
    return total_size


def _count_files(path: str, limit: int | None = None) -> int:
    """Count the total number of files in a folder (optionally short-circuiting)."""
    count = 0
    for p in Path(path).glob("**/*"):
        if p.is_file():
            count += 1
            if limit is not None and count > limit:
                return count
    return count


def _is_large_folder(
    path: str,
    size_threshold_gb: float = 5.0,
    file_count_threshold: int = 1000,
) -> bool:
    """Return True if a folder should use ``upload_large_folder``."""
    size_threshold_bytes = int(size_threshold_gb * 1024 * 1024 * 1024)
    file_count = _count_files(path, limit=file_count_threshold)
    if file_count > file_count_threshold:
        return True
    folder_size = _get_folder_size(path, limit=size_threshold_bytes)
    return folder_size > size_threshold_bytes


def _get_hf_api():
    """Import and instantiate ``HfApi`` (lazy import)."""
    from huggingface_hub import HfApi

    return HfApi()


def _require_dir(path: str) -> None:
    if not Path(path).is_dir():
        raise InvalidInputError(f"Path '{path}' does not exist or is not a directory")


def _literal_patterns(rels: list[str]) -> list[str]:
    """``ignore_patterns`` that match exactly ``rels``.

    The Hub client matches with ``fnmatch``, so names containing ``[``, ``*`` or
    ``?`` are escaped. Each pattern is checked against its own path, because a
    pattern that failed to match would upload the unredacted local file.
    """
    import fnmatch
    import glob

    patterns = []
    for rel in sorted(rels):
        pattern = glob.escape(rel)
        if not fnmatch.fnmatch(rel, pattern):
            raise CatalogError(f"Can't exclude {rel!r} from the upload safely; rename it")
        patterns.append(pattern)
    return patterns


def _staged_files(staged_dir: str) -> list[str]:
    """Files in a staging folder, relative and POSIX style (Hub caches skipped)."""
    base = Path(staged_dir)
    return sorted(
        p.relative_to(base).as_posix()
        for p in base.rglob("*")
        if p.is_file() and ".cache" not in p.relative_to(base).parts
    )


def _upload_folder(api: Any, folder: str, repo_id: str, repo_type: str, message: str, **kwargs):
    """Upload a folder, with ``upload_large_folder`` (resumable) when it is large."""
    if _is_large_folder(folder):
        # upload_large_folder makes its own commits and takes no message.
        api.upload_large_folder(folder_path=folder, repo_id=repo_id, repo_type=repo_type, **kwargs)
    else:
        api.upload_folder(
            folder_path=folder,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=message,
            **kwargs,
        )


def _push_folder(
    path: str,
    repo_id: str,
    repo_type: str,
    private: bool,
    commit_message: str | None,
    url: str,
    staged_dir: str | None = None,
    exclude: list[str] | None = None,
) -> PushResult:
    """Shared implementation for pushing a model or dataset folder.

    ``staged_dir`` holds files, at their folder-relative paths, uploaded in place
    of the local ones; the local versions are never uploaded. The staged files
    go up first, so if the folder upload then fails the repository still never
    holds the local versions. ``exclude`` lists folder-relative files never uploaded;
    a copy of one already in the repository (from an earlier push) is deleted first.
    """
    _require_dir(path)
    staged = _staged_files(staged_dir) if staged_dir else []
    patterns = _literal_patterns([*staged, *(exclude or [])])
    # Counted before the upload, so a file that changes meanwhile can't fail a push that
    # succeeded.
    left_out = {rel: (Path(path) / rel) for rel in exclude or []}
    files_uploaded = _count_files(path) - len(left_out)
    total_size = _get_folder_size(path) - sum(
        p.stat().st_size for p in left_out.values() if p.is_file()
    )

    api = _get_hf_api()
    message = commit_message or f"Upload {repo_type}"
    try:
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
        if exclude:
            existing = set(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))
            stale = sorted(set(exclude) & existing)
            if stale:  # one commit for all of them
                api.delete_files(
                    repo_id=repo_id,
                    delete_patterns=_literal_patterns(stale),
                    repo_type=repo_type,
                    commit_message=f"{message} (remove {len(stale)} file(s) left out of it)",
                )
        if staged:
            _upload_folder(api, staged_dir, repo_id, repo_type, f"{message} (redacted metadata)")
        extra = {"ignore_patterns": patterns} if patterns else {}
        _upload_folder(api, path, repo_id, repo_type, message, **extra)
    except Exception as e:
        raise CatalogError(f"Push failed: {e}") from e

    return PushResult(
        repo_id=repo_id,
        repo_type=repo_type,
        url=url,
        files_uploaded=files_uploaded,
        total_size_bytes=total_size,
    )


def push_model(
    path: str,
    repo_id: str,
    private: bool = False,
    commit_message: str | None = None,
) -> PushResult:
    """Push a model folder to the HuggingFace Hub.

    Raises:
        InvalidInputError: if ``path`` is not a directory.
        CatalogError: on upload failure.
    """
    return _push_folder(
        path=path,
        repo_id=repo_id,
        repo_type="model",
        private=private,
        commit_message=commit_message,
        url=f"https://huggingface.co/{repo_id}",
    )


def push_dataset(
    path: str,
    repo_id: str,
    private: bool = False,
    commit_message: str | None = None,
    *,
    coordinates: str = "keep",
    coordinate_decimals: int = 2,
    unredacted: str = "refuse",
    _unredacted_files: list[str] | None = None,
) -> PushResult:
    """Push a dataset folder to the HuggingFace Hub.

    Args:
        path: Dataset folder.
        repo_id: Hub repository id.
        private: Create the repository as private.
        commit_message: Commit message for the upload.
        coordinates: ``keep`` uploads per-file locations as they are;
            ``round`` rounds coordinate columns to ``coordinate_decimals``
            places; ``strip`` removes them. Both drop free-text location
            columns. Applies to the uploaded copies of CSV/TSV metadata, the
            ``dataset.json`` sites, a bioamla-generated ``README.md``, and the
            position embedded in WAV recorder metadata (GUANO, WAMD); the local
            folder is not changed (see
            :func:`bioamla.datasets.redacted_dataset_files` and
            :func:`bioamla.datasets.redacted_audio_files`). Earlier commits in the
            repository's history are not affected.
        coordinate_decimals: Decimal places kept by ``round`` (2 is about 1 km).
        unredacted: With ``round`` or ``strip``, what to do with the files the push
            can't vouch for, being neither redacted nor a kind known to carry no
            location (a hand-written README, JSON or text, GeoJSON, Parquet, images,
            audio other than WAV unless its FLAC or MP3 tags are clean, ...; see
            :func:`bioamla.datasets.unredacted_location_files`): ``refuse`` (the
            default) raises before anything is uploaded, ``skip`` leaves them out of
            the upload (deleting any copy an earlier push left in the repository),
            ``publish`` uploads them as they are.

    Raises:
        InvalidInputError: if ``path`` is not a directory, for an unknown
            ``coordinates`` or ``unredacted`` mode or bad ``coordinate_decimals``, or
            when ``unredacted="refuse"`` and such files exist.
        DatasetError: if a file that may carry locations can't be read or
            rewritten to redact it.
        CatalogError: on upload failure.
    """
    import tempfile

    from bioamla.datasets.redact import redacted_audio_files, redacted_dataset_files

    _require_dir(path)
    # A caller that already listed them (push_dataset_folder) passes the list along.
    found = (
        unredacted_files(path, coordinates, unredacted, coordinate_decimals)
        if _unredacted_files is None
        else _unredacted_files
    )
    excluded = found if unredacted == "skip" else []
    with tempfile.TemporaryDirectory(prefix="bioamla-redacted-") as workdir:
        for rel, content in redacted_dataset_files(path, coordinates, coordinate_decimals).items():
            target = Path(workdir) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        redacted_audio_files(path, coordinates, coordinate_decimals, workdir)
        return _push_folder(
            path=path,
            repo_id=repo_id,
            repo_type="dataset",
            private=private,
            commit_message=commit_message,
            url=f"https://huggingface.co/datasets/{repo_id}",
            staged_dir=workdir,
            exclude=excluded,
        )


UNREDACTED_MODES = ("refuse", "skip", "publish")


def unredacted_files(
    path: str | Path,
    coordinates: str,
    unredacted: str = "refuse",
    coordinate_decimals: int = 2,
    *,
    card: bool = False,
) -> list[str]:
    """The files in a dataset folder that a ``round`` or ``strip`` push can't vouch for
    (neither redacted nor a kind known to carry no location; see
    :func:`bioamla.datasets.unredacted_location_files`), after checking the modes; none
    for ``keep``, which publishes every location as it is. ``card`` says the push writes
    a generated card over ``README.md`` first.

    Raises:
        InvalidInputError: For an unknown ``coordinates`` or ``unredacted`` mode or bad
            ``coordinate_decimals``, or when ``unredacted`` is ``refuse`` and such files
            exist (naming them).
    """
    files = _unvouched_files(path, coordinates, unredacted, coordinate_decimals, card=card)
    if files and unredacted == "refuse":
        raise InvalidInputError(_unvouched_refusal(files, coordinates))
    return files


def _unvouched_files(
    path: str | Path,
    coordinates: str,
    unredacted: str = "refuse",
    coordinate_decimals: int = 2,
    *,
    card: bool = False,
) -> list[str]:
    """:func:`unredacted_files` without the refusal: the modes are checked, and the files
    listed whatever ``unredacted`` says."""
    from bioamla import datasets

    _check_modes(coordinates, unredacted, coordinate_decimals)
    if coordinates == "keep":
        return []
    return datasets.unredacted_location_files(path, card=card)


def _check_modes(coordinates: str, unredacted: str, coordinate_decimals: int) -> None:
    """Raise InvalidInputError for an unknown coordinate or unredacted mode."""
    from bioamla.datasets.redact import check_coordinate_mode

    check_coordinate_mode(coordinates, coordinate_decimals)
    if unredacted not in UNREDACTED_MODES:
        raise InvalidInputError(
            f"unredacted must be one of {', '.join(UNREDACTED_MODES)}, not {unredacted!r}"
        )


def _unvouched_refusal(files: list[str], coordinates: str) -> str:
    """Why a push with ``unredacted="refuse"`` stops, naming the first few ``files``."""
    shown = ", ".join(files[:5]) + (f" and {len(files) - 5} more" if len(files) > 5 else "")
    return (
        f"{len(files)} file(s) may hold a location --coordinates {coordinates} doesn't "
        f"redact (only the manifest, a generated card, the license files, and tables and "
        f"WAV/FLAC/MP3 audio holding no location it can see are vouched for): {shown}. "
        "Remove or redact them, or choose --unredacted skip (leave them out) or "
        "--unredacted publish (upload them as they are)."
    )


def _detect_audio_column(features: Any, audio_column: str | None) -> str:
    """Find the dataset's audio column (an ``Audio`` feature), or validate the override."""
    Audio = import_extra("datasets", "ml").Audio

    if audio_column is not None:
        if audio_column not in features:
            raise InvalidInputError(f"Audio column {audio_column!r} not found in dataset")
        return audio_column
    for name, feature in features.items():
        if isinstance(feature, Audio):
            return name
    raise InvalidInputError(
        "No audio column found in dataset (no Audio feature); pass audio_column explicitly"
    )


def _detect_label_column(features: Any, label_column: str | None) -> str:
    """Find a label column: an explicit override, a ClassLabel feature, or a known name."""
    ClassLabel = import_extra("datasets", "ml").ClassLabel

    if label_column is not None:
        if label_column not in features:
            raise InvalidInputError(f"Label column {label_column!r} not found in dataset")
        return label_column
    for name, feature in features.items():
        if isinstance(feature, ClassLabel):
            return name
    for candidate in _LABEL_COLUMN_CANDIDATES:
        if candidate in features:
            return candidate
    raise InvalidInputError(
        "No label column found in dataset; pass label_column explicitly "
        f"(looked for a ClassLabel feature or one of {_LABEL_COLUMN_CANDIDATES})"
    )


def _extract_audio(cell: Any) -> tuple[Any, int, str | None]:
    """Return ``(mono_array, sample_rate, path)`` from a decoded audio cell.

    Supports both the legacy dict form (``{"array", "sampling_rate", "path"}``)
    and the ``torchcodec`` ``AudioDecoder`` returned by ``datasets`` >= 4.
    """
    if hasattr(cell, "get_all_samples"):
        samples = cell.get_all_samples()
        array = samples.data.numpy()
        if array.ndim == 2:
            array = array.mean(axis=0) if array.shape[0] > 1 else array[0]
        return array, int(samples.sample_rate), None
    if isinstance(cell, dict):
        return cell["array"], int(cell["sampling_rate"]), cell.get("path")
    raise InvalidInputError(f"Unrecognized audio cell type: {type(cell).__name__}")


def _list_label_names(value: Any, label_feature: Any) -> list[str]:
    """The label names in one row of a list-valued label column (missing items dropped)."""
    return [
        _label_to_str(v, label_feature.feature)
        for v in value or []
        if not _is_missing_label(v, label_feature.feature)
    ]


def _is_label_list(feature: Any) -> bool:
    """Whether a label feature is a list of single labels (a multi-label column)."""
    hf_datasets = import_extra("datasets", "ml")
    lists = (hf_datasets.List, hf_datasets.LargeList, hf_datasets.Sequence)
    return isinstance(feature, lists) and isinstance(
        feature.feature, (hf_datasets.ClassLabel, hf_datasets.Value)
    )


def _check_single_label(
    feature: Any, label_col: str, doing: str = "pulling", *, allow_lists: bool = False
) -> None:
    """Refuse a label column that doesn't hold one label per row (e.g. a list).

    ``doing`` names what needs the single label (``"pulling"``, ``"training"``) in the
    message. With ``allow_lists``, a list of single labels (multi-label) is accepted too.
    """
    hf_datasets = import_extra("datasets", "ml")
    if allow_lists and _is_label_list(feature):
        return
    if not isinstance(feature, (hf_datasets.ClassLabel, hf_datasets.Value)):
        kind = type(feature).__name__
        raise InvalidInputError(
            f"Label column {label_col!r} holds a {kind} per row, not one label "
            f"(a multi-label dataset?); {doing} needs one label per row, and multi-label "
            "datasets aren't supported yet. Pick another column with label_column"
        )


def _check_label_column_early(repo_id: str, config: str | None, label_column: str) -> None:
    """Refuse a list-valued ``label_column`` from the dataset's declared features, before
    any audio is downloaded. Datasets that declare no features are checked after loading.
    """
    load_dataset_builder = import_extra("datasets", "ml").load_dataset_builder
    try:
        features = load_dataset_builder(repo_id, config).info.features
    except Exception:  # noqa: BLE001 - no metadata here (scripts, subset folders): check later
        return
    if features is not None and label_column in features:
        _check_single_label(features[label_column], label_column, allow_lists=True)


def _is_missing_label(value: Any, feature: Any) -> bool:
    """A null, NaN or empty label, or ClassLabel's -1 (no label).

    A -1 in a plain integer column is kept: only ``ClassLabel`` defines it as missing.
    """
    ClassLabel = import_extra("datasets", "ml").ClassLabel

    if value is None or (isinstance(value, float) and math.isnan(value)):
        return True
    if isinstance(feature, ClassLabel) and isinstance(value, int):
        return value < 0
    return isinstance(value, str) and not value.strip()


def _provenance_columns(features: Any, used: set[str]) -> dict[str, str]:
    """The metadata.csv provenance columns (:data:`_PROVENANCE_COLUMNS`) this dataset can
    fill, each mapped to the dataset column it comes from. Columns in ``used`` (the
    audio and label columns) are never taken."""
    by_lower = {name.lower(): name for name in features if name not in used}
    found: dict[str, str] = {}
    for out, candidates in _PROVENANCE_COLUMNS.items():
        for candidate in candidates:
            name = by_lower.get(candidate)
            if name is not None and name not in found.values():
                found[out] = name
                break
    return found


_PROVENANCE_MAX_CHARS = 500


def _provenance_value(value: Any) -> str:
    """A provenance cell as one line of plain text.

    The values come from someone else's dataset and end up in metadata.csv, the
    attribution file and the dataset card, so they're made inert there: a list is
    joined with ``"; "``, a missing value is empty, whitespace (newlines included) is
    collapsed to single spaces, the text is capped at 500 characters, and a value that
    a spreadsheet would run as a formula (see :func:`_runs_as_formula`) gets a leading
    ``'``. A protocol-relative URL (``//creativecommons.org/...``, as Xeno-canto
    writes licenses) is made ``https:``.
    """
    if isinstance(value, list | tuple):
        value = "; ".join(_provenance_value(item) for item in value if item is not None)
    elif isinstance(value, dict):
        value = json.dumps(value, ensure_ascii=False, default=str)
    if value is None:
        return ""
    text = " ".join(str(value).split())[:_PROVENANCE_MAX_CHARS]
    if text.lower() in ("none", "nan"):
        return ""
    if text.startswith("//"):
        return "https:" + text
    return "'" + text if _runs_as_formula(text) else text


_PLAIN_NUMBER = re.compile(r"[+-]?\d+(\.\d+)?", re.ASCII)


def _runs_as_formula(text: str) -> bool:
    """Whether a spreadsheet could read ``text`` as a formula: it starts with ``=``,
    ``+``, ``-`` or ``@`` (``-2+3+cmd|...`` runs as one too). Only a lone ``-`` and a
    plain number such as ``-1`` are left as they are."""
    if text[:1] not in ("=", "+", "-", "@"):
        return False
    return not (text == "-" or _PLAIN_NUMBER.fullmatch(text))


def _label_to_str(value: Any, feature: Any) -> str:
    """Render a label cell as a folder-safe string (decoding ClassLabel ints)."""
    ClassLabel = import_extra("datasets", "ml").ClassLabel

    if isinstance(feature, ClassLabel) and isinstance(value, int):
        return feature.int2str(value)
    return str(value)


def pull_dataset(
    repo_id: str,
    dest: str,
    *,
    split: str | None = None,
    config: str | None = None,
    audio_column: str | None = None,
    label_column: str | None = None,
    sample_rate: int | None = 16000,
    layout: str = "both",
    verbose: bool = True,
) -> PullResult:
    """Pull a HuggingFace audio dataset into the local labeled-folder layout.

    Downloads ``repo_id`` and materializes it to ``dest`` as label-named
    subdirectories (AudioFolder) and/or a ``metadata.csv`` — the same layout
    :func:`bioamla.datasets.extract_labeled_dataset` produces and that
    ``models ast train`` consumes directly.

    Args:
        repo_id: HuggingFace dataset id (e.g. ``"ashraq/esc50"``).
        dest: Destination dataset directory (created if missing).
        split: A single split to pull (e.g. ``"train"``); all splits when omitted.
        config: Dataset config/subset name, or a folder of the repository that holds
            a subset's Parquet files (e.g. ``"HSN"`` for ``samuelstevens/BirdSet``);
            see :func:`load_hub_dataset`.
        audio_column: Override the auto-detected audio column.
        label_column: Override the auto-detected label column.
        sample_rate: Resample clips to this rate (16000 for AST); ``None`` keeps
            the source rate.
        layout: ``"both"`` (label subdirs + metadata.csv), ``"audiofolder"``
            (label subdirs only), or ``"flat"`` (one dir + metadata.csv).
        verbose: Log progress.

    Returns:
        A :class:`~bioamla.catalogs._models.PullResult`.

    Per-row provenance is carried into ``metadata.csv`` when the dataset has it: a
    license column (``license``, ``licence``, ``attr_lic``) as ``license``, the
    recordist or author as ``attribution``, a URL as ``attr_url`` and the source
    collection as ``source``, the columns bioamla's license tooling reads, each made one
    line of inert text (see :func:`_provenance_value`). Xeno-canto's protocol-relative
    license URLs (``//creativecommons.org/...``) get ``https:``.

    A label column holding a list of labels per row (a multi-label dataset) is pulled
    into one folder, without class folders, with a ``labels`` column in ``metadata.csv``
    holding each clip's labels joined with ``;`` (empty for a clip with no event, which
    is kept). ``models ast train`` reads that column back and trains multi-label.

    Rows with no label (null, NaN, empty, or ClassLabel's ``-1``; a ``-1`` in a plain
    integer column is a label) are left out, counted in
    the result's ``skipped_unlabeled`` and logged as a warning.

    Raises:
        InvalidInputError: On bad ``layout``, a dataset with no usable audio/label
            column, a label column that holds something other than one label or a list
            of labels per row, a multi-label pull with ``layout="audiofolder"``, or one
            where no row has a label.
        CatalogError: On download/materialization failure.
    """
    if layout not in ("both", "audiofolder", "flat"):
        raise InvalidInputError(f"Invalid layout: {layout!r} (expected both|audiofolder|flat)")

    from bioamla.audio import save_audio
    from bioamla.datasets._metadata import write_metadata_csv
    from bioamla.datasets.annotation_utils import create_label_map

    hf_datasets = import_extra("datasets", "ml")
    Audio, Dataset = hf_datasets.Audio, hf_datasets.Dataset

    if label_column is not None:
        _check_label_column_early(repo_id, config, label_column)
    try:
        loaded = load_hub_dataset(repo_id, config, split=split)
    except Exception as e:
        raise CatalogError(f"Failed to load dataset {repo_id!r}: {e}") from e

    # Normalize to {split_name: Dataset}.
    splits: dict[str, Dataset] = {split: loaded} if isinstance(loaded, Dataset) else dict(loaded)

    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)
    subdir_by_label = layout != "flat"
    write_csv = layout != "audiofolder"

    rows: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}
    skipped: dict[str, int] = {}
    skipped_columns: set[str] = set()
    provenance_fields: set[str] = set()
    multi_label = False
    try:
        # Check every split's labels (already in memory) before any audio is written,
        # so a refusal leaves no half-written dataset behind.
        plans = []
        any_label = False
        for split_name, ds in splits.items():
            audio_col = _detect_audio_column(ds.features, audio_column)
            label_col = _detect_label_column(ds.features, label_column)
            label_feature = ds.features[label_col]
            _check_single_label(label_feature, label_col, allow_lists=True)
            multi = _is_label_list(label_feature)
            if multi and layout == "audiofolder":
                raise InvalidInputError(
                    f"Label column {label_col!r} holds a list of labels per row; a "
                    "multi-label pull keeps its labels in metadata.csv, so it needs "
                    "layout both or flat"
                )
            if multi:
                for idx, value in enumerate(ds[label_col]):
                    names = _list_label_names(value, label_feature)
                    clash = next((n for n in names if ";" in n), None)
                    if clash is not None:
                        raise InvalidInputError(
                            f"The label {clash!r} (row {idx} of {split_name!r}) contains "
                            "';', which separates a clip's labels in metadata.csv"
                        )
                    any_label = any_label or bool(names)
            plans.append((split_name, ds, audio_col, label_col, label_feature, multi))
        if len({plan[-1] for plan in plans}) > 1:
            raise InvalidInputError(
                f"Some splits of {repo_id!r} hold one label per row and others a list; pull "
                "them one split at a time"
            )
        multi_label = any(plan[-1] for plan in plans)
        if multi_label and not any_label:
            raise InvalidInputError(
                f"No clip of {repo_id!r} has a label (every list is empty), so there is "
                "nothing to train on; pick another column with label_column"
            )

        for split_name, ds, audio_col, label_col, label_feature, multi in plans:
            provenance = _provenance_columns(ds.features, {audio_col, label_col})
            provenance_fields.update(provenance)
            # Rows with no label are left out (and counted) before any audio is decoded.
            # In a multi-label column an empty list is a clip with no event, and is kept.
            keep = [
                i
                for i, value in enumerate(ds[label_col])
                if multi or not _is_missing_label(value, label_feature)
            ]
            missing = len(ds) - len(keep)
            if missing:
                skipped[split_name] = missing
                skipped_columns.add(label_col)
                logger.warning(
                    f"{repo_id} [{split_name}]: skipping {missing} of {len(ds)} rows "
                    f"with no label in {label_col!r}"
                )
                ds = ds.select(keep)
            if sample_rate is not None:
                ds = ds.cast_column(audio_col, Audio(sampling_rate=sample_rate))

            written = 0
            for idx, example in zip(keep, ds, strict=True):
                array, sr, path = _extract_audio(example[audio_col])
                stem = Path(path).stem if path else f"{idx:06d}"
                fname = f"{idx:06d}_{stem}.wav"
                if multi:
                    # Several labels or none: one folder, the labels in metadata.csv.
                    names = _list_label_names(example[label_col], label_feature)
                    rel = fname
                    row = {"file_name": rel, "labels": ";".join(names), "split": split_name}
                else:
                    label = _label_to_str(example[label_col], label_feature)
                    rel = f"{label}/{fname}" if subdir_by_label else fname
                    row = {"file_name": rel, "label": label, "split": split_name}
                out_path = dest_path / rel
                save_audio(str(out_path), array, sr, format="wav")
                row.update(
                    {out: _provenance_value(example[col]) for out, col in provenance.items()}
                )
                rows.append(row)
                written += 1
            split_counts[split_name] = written
            if verbose:
                logger.info(f"{repo_id} [{split_name}]: wrote {written} clips")
    except (InvalidInputError, CatalogError):
        raise
    except Exception as e:
        raise CatalogError(f"Failed to materialize dataset {repo_id!r}: {e}") from e

    if not rows and skipped:
        columns = ", ".join(sorted({repr(c) for c in skipped_columns}))
        raise InvalidInputError(
            f"No row of {repo_id!r} has a label in {columns} "
            f"({sum(skipped.values())} without one), so there is nothing to pull; "
            "pick another column with label_column"
        )

    if multi_label:
        labels = sorted({name for r in rows for name in r["labels"].split(";") if name})
        metadata_file = None
        if write_csv and rows:
            metadata_path = dest_path / "metadata.csv"
            fields = {"file_name", "labels", "split"} | provenance_fields
            write_metadata_csv(metadata_path, rows, fields, merge_existing=False)
            metadata_file = str(metadata_path)
        empty = sum(1 for r in rows if not r["labels"])
        logger.info(
            f"{repo_id}: multi-label, {len(labels)} labels; {empty} of {len(rows)} clips "
            "have none (no event)"
        )
        return PullResult(
            repo_id=repo_id,
            dest=str(dest_path),
            url=f"https://huggingface.co/datasets/{repo_id}",
            files_written=sum(split_counts.values()),
            labels=labels,
            splits=split_counts,
            metadata_file=metadata_file,
            skipped_unlabeled=skipped,
        )

    label_map = create_label_map([r["label"] for r in rows if r["label"]])
    if len(label_map) == 1:
        logger.warning(
            f"Every clip pulled from {repo_id!r} has the label {next(iter(label_map))!r}; a "
            "classifier needs at least two. A sliced split (train[:N]) takes the first N rows "
            "in the dataset's order, which may be sorted by label."
        )
    for row in rows:
        row["target"] = label_map.get(row["label"], "")

    metadata_file = None
    if write_csv and rows:
        metadata_path = dest_path / "metadata.csv"
        fields = {"file_name", "label", "target", "split"} | provenance_fields
        write_metadata_csv(metadata_path, rows, fields, merge_existing=False)
        metadata_file = str(metadata_path)

    return PullResult(
        repo_id=repo_id,
        dest=str(dest_path),
        url=f"https://huggingface.co/datasets/{repo_id}",
        files_written=sum(split_counts.values()),
        labels=sorted(label_map, key=lambda label_value: label_map[label_value]),
        splits=split_counts,
        metadata_file=metadata_file,
        skipped_unlabeled=skipped,
    )


def scan_cache(*, models: bool = True, datasets: bool = True) -> list[CachedRepo]:
    """List repos in the local HuggingFace cache, optionally filtered by type.

    Datasets/models pulled or loaded from the Hub are cached in HF's own format
    so repeat grabs are fast; this reports what's taking up space.

    Args:
        models: Include cached models.
        datasets: Include cached datasets.

    Returns:
        Matching :class:`~bioamla.catalogs._models.CachedRepo` entries.
    """
    from huggingface_hub import scan_cache_dir

    repos: list[CachedRepo] = []
    for repo in scan_cache_dir().repos:
        if (repo.repo_type == "model" and models) or (repo.repo_type == "dataset" and datasets):
            repos.append(CachedRepo(repo.repo_id, repo.repo_type, repo.size_on_disk))
    return repos


def purge_cache(*, models: bool = True, datasets: bool = True) -> PurgeResult:
    """Delete repos from the local HuggingFace cache.

    Per-repo deletion failures are collected into ``PurgeResult.failures`` rather
    than aborting the whole purge.

    Args:
        models: Purge cached models.
        datasets: Purge cached datasets.

    Returns:
        A :class:`~bioamla.catalogs._models.PurgeResult` with the count deleted,
        bytes freed, and any per-repo failures.
    """
    import shutil

    from huggingface_hub import constants, scan_cache_dir

    cache_path = Path(constants.HF_HUB_CACHE)
    deleted = 0
    freed = 0
    failures: list[str] = []

    for repo in scan_cache_dir().repos:
        keep = (repo.repo_type == "model" and models) or (repo.repo_type == "dataset" and datasets)
        if not keep:
            continue
        try:
            for revision in repo.revisions:
                shutil.rmtree(revision.snapshot_path, ignore_errors=True)
            repo_dir = cache_path / f"{repo.repo_type}s--{repo.repo_id.replace('/', '--')}"
            if repo_dir.exists():
                shutil.rmtree(repo_dir, ignore_errors=True)
            deleted += 1
            freed += repo.size_on_disk
        except Exception as e:  # noqa: BLE001 - record per-repo failure, continue purge
            failures.append(f"{repo.repo_id}: {e}")

    return PurgeResult(deleted=deleted, freed_bytes=freed, failures=failures)
