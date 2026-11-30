"""
Coordinate redaction for publishing datasets.

Recorder metadata puts each file's exact ``latitude``/``longitude`` in a
dataset's ``metadata.csv``, catalog downloads add a ``location`` (a place name,
or ``"lat,lon"`` for iNaturalist), and the manifest summarizes coordinates as
``sites``. For sensitive species or private land those shouldn't be published
as-is. The functions here build redacted copies of a dataset's files for upload,
leaving the local dataset untouched:

- ``round``: coordinate columns are rounded to a number of decimal places (2 is
  about 1 km, 1 about 11 km, 0 about 111 km).
- ``strip``: coordinate columns are dropped and the manifest lists no sites.

Either way, free-text location columns are dropped, since text can't be rounded.
The same modes apply to the position recorders embed in WAV files (GUANO and
Wildlife Acoustics WAMD), via :func:`redacted_audio_files`.

Any other file can't be vouched for: :func:`unredacted_location_files` lists every
file that is neither redacted nor a kind known to carry no location (audio and
tables are vouched for when what they hold besides the redacted fields looks like no
location), so a push can refuse, skip or publish them.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

from bioamla.datasets.manifest import CARD_MARKER as _CARD_MARKER
from bioamla.datasets.manifest import card_was_edited, is_generated_card, rehash_card
from bioamla.exceptions import DatasetError, InvalidInputError

COORDINATE_MODES = ("keep", "round", "strip")
# Header names (compared case-insensitively) holding a latitude or longitude.
LATITUDE_COLUMNS = ("latitude", "lat")
LONGITUDE_COLUMNS = ("longitude", "lon", "lng", "long")
# Free-text location columns: a place name, or "lat,lon" (iNaturalist).
LOCATION_TEXT_COLUMNS = ("location", "locality")
_TABLE_DELIMITERS = {".csv": ",", ".tsv": "\t"}
_SITES_LINE = "- **Sites:**"


def check_coordinate_mode(mode: str, decimals: int) -> None:
    """
    Validate a coordinate mode and rounding precision.

    Raises:
        InvalidInputError: For an unknown mode or ``decimals`` outside 0-6.
    """
    if mode not in COORDINATE_MODES:
        raise InvalidInputError(
            f"Unknown coordinate mode {mode!r}; use one of {', '.join(COORDINATE_MODES)}"
        )
    if not 0 <= decimals <= 6:
        raise InvalidInputError(f"coordinate decimals must be between 0 and 6, got {decimals}")


def _kind(column: str) -> str | None:
    """``"coordinate"``, ``"text"`` or None for a header name."""
    name = column.strip().lower()
    if name in LATITUDE_COLUMNS or name in LONGITUDE_COLUMNS:
        return "coordinate"
    if name in LOCATION_TEXT_COLUMNS:
        return "text"
    return None


def location_columns(fieldnames: list[str]) -> list[str]:
    """The headers in ``fieldnames`` that carry a location (coordinates or place text)."""
    return [f for f in fieldnames if _kind(f) is not None]


def redact_rows(
    rows: list[dict[str, Any]], fieldnames: list[str], mode: str, decimals: int = 2
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Round or strip the location columns of metadata rows.

    Args:
        rows: Metadata rows (not modified).
        fieldnames: Their column order.
        mode: ``keep``, ``round`` or ``strip``.
        decimals: Decimal places kept by ``round``.

    Returns:
        ``(rows, fieldnames)``: copies with coordinate columns rounded (values
        that aren't numbers are blanked) or dropped. Free-text location columns
        are dropped in both modes.

    Raises:
        InvalidInputError: For an unknown mode or bad ``decimals``.
    """
    check_coordinate_mode(mode, decimals)
    if mode == "keep":
        return [dict(r) for r in rows], list(fieldnames)

    drop = {f for f in fieldnames if _kind(f) == "text"}
    if mode == "strip":
        drop |= {f for f in fieldnames if _kind(f) == "coordinate"}
    rounded = [f for f in fieldnames if f not in drop and _kind(f) == "coordinate"]

    redacted = []
    for row in rows:
        new = {k: v for k, v in row.items() if k not in drop}
        for column in rounded:
            value = new.get(column)
            if value in (None, ""):
                continue
            try:
                new[column] = f"{round(float(value), decimals):.{decimals}f}"
            except (TypeError, ValueError):
                new[column] = ""  # never publish a value we couldn't round
        redacted.append(new)
    return redacted, [f for f in fieldnames if f not in drop]


def redact_sites(sites: list[dict[str, Any]], mode: str, decimals: int = 2) -> list[dict[str, Any]]:
    """
    Round or drop a manifest's ``sites``, merging sites that round together.

    Raises:
        InvalidInputError: For an unknown mode or bad ``decimals``.
    """
    check_coordinate_mode(mode, decimals)
    if mode == "keep":
        return [dict(s) for s in sites]
    if mode == "strip":
        return []
    merged: dict[tuple[float, float], int] = {}
    for site in sites:
        try:
            key = (
                round(float(site["latitude"]), decimals),
                round(float(site["longitude"]), decimals),
            )
        except (KeyError, TypeError, ValueError):
            continue
        merged[key] = merged.get(key, 0) + int(site.get("files") or 0)
    return [
        {"latitude": lat, "longitude": lon, "files": n} for (lat, lon), n in sorted(merged.items())
    ]


def _tables(base: Path) -> list[Path]:
    return sorted(p for p in base.rglob("*") if p.suffix.lower() in _TABLE_DELIMITERS)


def _read_table(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Read a CSV/TSV. Raises DatasetError if it can't be read cleanly."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=_TABLE_DELIMITERS[path.suffix.lower()])
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise DatasetError(f"Can't read {path.name} to redact it: {e}") from e
    if any(None in row for row in rows):
        raise DatasetError(f"Can't redact {path.name}: a row has more fields than the header")
    return fieldnames, rows


def has_location_columns(dataset_dir: str | Path) -> bool:
    """
    Whether any CSV/TSV in the dataset has a location column with a value.

    Files that can't be read are skipped (this only decides whether to warn).
    """
    for path in _tables(Path(dataset_dir)):
        try:
            fieldnames, rows = _read_table(path)
        except DatasetError:
            continue
        columns = location_columns(fieldnames)
        if columns and any(row.get(c) for row in rows for c in columns):
            return True
    return False


def redacted_dataset_files(
    dataset_dir: str | Path, mode: str, decimals: int = 2
) -> dict[str, bytes]:
    """
    Build redacted copies of a dataset's files that carry locations.

    Covers every CSV/TSV with a location column, the ``dataset.json``
    manifest's ``sites``, and a ``README.md`` that bioamla generated (rebuilt
    from the redacted manifest, or with its Sites line removed when there is
    nothing to rebuild it from). A hand-written README is left alone.

    Args:
        dataset_dir: Dataset directory.
        mode: ``keep``, ``round`` or ``strip``.
        decimals: Decimal places kept by ``round``.

    Returns:
        Mapping of path (relative to ``dataset_dir``, POSIX style) to the
        redacted file content. Empty for ``keep``, or when nothing carries a
        location.

    Raises:
        InvalidInputError: For an unknown mode or bad ``decimals``.
        DatasetError: If a file that may carry locations can't be read or
            parsed (it is never uploaded unredacted).
    """
    from bioamla.datasets.manifest import (
        DatasetManifest,
        build_dataset_card,
        build_manifest_from_metadata,
        card_license,
    )

    check_coordinate_mode(mode, decimals)
    if mode == "keep":
        return {}

    base = Path(dataset_dir)
    out: dict[str, bytes] = {}

    for path in _tables(base):
        fieldnames, rows = _read_table(path)
        if not location_columns(fieldnames):
            continue
        rows, fieldnames = redact_rows(rows, fieldnames, mode, decimals)
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer,
            fieldnames=fieldnames,
            delimiter=_TABLE_DELIMITERS[path.suffix.lower()],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        out[path.relative_to(base).as_posix()] = buffer.getvalue().encode("utf-8")

    manifest: DatasetManifest | None = None
    manifest_path = base / "dataset.json"
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            raise DatasetError(f"Can't read dataset.json to redact it: {e}") from e
        if data.get("sites"):
            data["sites"] = redact_sites(data["sites"], mode, decimals)
            out["dataset.json"] = (json.dumps(data, indent=2, default=str) + "\n").encode("utf-8")
        manifest = DatasetManifest.from_dict(data)
    elif (base / "metadata.csv").exists():
        manifest = build_manifest_from_metadata(str(base))
        manifest.sites = redact_sites(manifest.sites, mode, decimals)

    readme = base / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8", errors="replace")
        if _CARD_MARKER in text and not card_was_edited(text):
            if manifest is not None:
                card = build_dataset_card(
                    manifest,
                    published_decimals=decimals if mode == "round" else None,
                    license=card_license(text),
                )
            else:
                card = rehash_card(
                    "".join(
                        line
                        for line in text.splitlines(keepends=True)
                        if not line.startswith(_SITES_LINE)
                    )
                )
            out["README.md"] = card.encode("utf-8")

    return out


# Top-level files a redacted push can publish as they are: bioamla writes the license
# files from the attribution columns, and git attributes hold only path patterns.
_VOUCHED_NAMES = frozenset({"LICENSE", "ATTRIBUTIONS.md", ".gitattributes", ".gitignore"})


def _not_uploaded(rel: str) -> bool:
    """Files the Hub client never uploads (git internals and its own caches)."""
    parts = rel.split("/")
    return ".git" in parts or any(
        a == ".cache" and b == "huggingface" for a, b in zip(parts, parts[1:], strict=False)
    )


def _table_may_hold_location(path: Path) -> bool:
    """Whether a CSV/TSV may hold a location its redaction leaves in it: a column whose
    name mentions one but isn't a recognized location column, or a value elsewhere
    that looks like coordinates."""
    from bioamla.audio._tags import looks_like_coordinates, mentions_location

    try:
        fieldnames, rows = _read_table(path)
    except DatasetError:
        return True
    redacted = set(location_columns(fieldnames))
    others = [name for name in fieldnames if name not in redacted]
    if any(mentions_location(name) for name in others):
        return True
    return any(
        looks_like_coordinates(value) or _COORDINATE_QUERY.search(value)
        for row in rows
        for name in others
        if (value := row.get(name) or "")
    )


# A URL query or fragment parameter naming a coordinate (``?lat=35.12&lon=-83.45``,
# ``#lat=35.12``), which the
# number-pair check doesn't see.
_COORDINATE_QUERY = re.compile(r"[?&;#](lat|lon|lng|long|latitude|longitude)=", re.IGNORECASE)


def unredacted_location_files(dataset_dir: str | Path, *, card: bool = False) -> list[str]:
    """
    List the files a redacted push can't vouch for: any that may carry a location
    the redaction doesn't change.

    A file is vouched for only when the push redacts it or it is a kind known to
    carry no location:

    - CSV/TSV tables, whose location columns are redacted, when no other column
      is named for a location or holds a value that looks like coordinates; and
      the ``dataset.json`` manifest (its sites are redacted);
    - WAV, FLAC and MP3 audio whose metadata, apart from the WAV recorder position
      the push redacts, can all be read and holds nothing that looks like a
      location (a word such as ``latitude``, ``GPS`` or ``location``, or a value
      that looks like coordinates);
    - a ``README.md`` that bioamla generated, when there is a manifest or
      ``metadata.csv`` to rebuild it from, or any ``README.md`` when ``card`` is
      set, because the push writes a generated card over it first;
    - ``LICENSE``, ``ATTRIBUTIONS.md``, ``.gitattributes`` and ``.gitignore`` at
      the top of the folder.

    Everything else is listed: a hand-written README, JSON or text, GeoJSON, GPX,
    KML, shapefiles, YAML, XML, Parquet, images, other audio formats, and so on.
    The checks of tables and audio metadata look for what can be recognized; they
    can't catch a place named in free text without a location word.
    Files the Hub client never uploads (``.git``, ``.cache/huggingface``) are not.

    Args:
        dataset_dir: Dataset directory.
        card: The push writes a generated dataset card to ``README.md`` first.

    Returns:
        Paths relative to ``dataset_dir``.
    """
    from bioamla.audio._riffy import is_wav_path
    from bioamla.audio._tags import TAGGED_SUFFIXES, tags_may_hold_location

    base = Path(dataset_dir)
    rebuilt = (base / "dataset.json").exists() or (base / "metadata.csv").exists()
    found: list[str] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base).as_posix()
        suffix = path.suffix.lower()
        if _not_uploaded(rel) or rel in _VOUCHED_NAMES or rel == "dataset.json":
            continue
        if suffix in _TABLE_DELIMITERS:
            if not _table_may_hold_location(path):
                continue
        elif is_wav_path(path) or suffix in TAGGED_SUFFIXES:
            if not tags_may_hold_location(path):
                continue
        elif rel == "README.md" and (card or (rebuilt and is_generated_card(path))):
            continue
        found.append(rel)
    return found


def redact_wav_location(src: str | Path, dest: str | Path, mode: str, decimals: int = 2) -> bool:
    """
    Write a copy of a WAV with the location in its recorder metadata redacted.

    GUANO: ``round`` rounds ``Loc Position`` and removes every other positional
    field (``Loc Elevation``, ``Loc Accuracy``, vendor GPS keys), since an
    elevation narrows down a rounded position and other formats can't be
    rounded safely; ``strip`` removes them all. Wildlife Acoustics WAMD (a
    ``wamd`` chunk, or WAMD in a ``junk`` chunk): ``round`` rounds the GPS
    waypoint, keeping its datum and dropping its altitude, and removes the GPS
    track; ``strip`` removes both.

    The audio and all other chunks are streamed across unchanged, so this works
    for any WAV (PCM, float, extensible; RIFF or RF64) without loading it into
    memory.

    Args:
        src: Source WAV (not modified).
        dest: Where to write the redacted copy (only written when something
            changed).
        mode: ``keep``, ``round`` or ``strip``.
        decimals: Decimal places kept by ``round``.

    Returns:
        True if ``src`` carried a location and ``dest`` was written.

    Raises:
        InvalidInputError: For an unknown mode or bad ``decimals``.
        DatasetError: If the WAV can't be parsed or rewritten.
    """
    from bioamla.audio._riffy import rewrite_wav_location
    from bioamla.exceptions import BioamlaError

    check_coordinate_mode(mode, decimals)
    if mode == "keep":
        return False
    try:
        return rewrite_wav_location(src, dest, mode, decimals)
    except BioamlaError as e:
        raise DatasetError(f"Can't redact the location in {Path(src).name}: {e}") from e
    except Exception as e:  # noqa: BLE001 - anything unexpected must not mean an unredacted upload
        raise DatasetError(f"Can't redact the location in {Path(src).name}: {e}") from e


def _wav_paths(base: Path) -> list[Path]:
    from bioamla.audio._riffy import is_wav_path

    return sorted(p for p in base.rglob("*") if p.is_file() and is_wav_path(p))


def redacted_audio_files(
    dataset_dir: str | Path, mode: str, decimals: int, workdir: str | Path
) -> dict[str, Path]:
    """
    Write redacted copies of a dataset's WAVs that carry a location.

    Only headers are read to decide which files need a copy. Each copy is
    checked afterwards: in ``strip`` mode it must carry no location at all.

    Args:
        dataset_dir: Dataset directory (not modified).
        mode: ``keep``, ``round`` or ``strip``.
        decimals: Decimal places kept by ``round``.
        workdir: Directory the redacted copies are written under (mirroring the
            dataset's layout); the caller cleans it up.

    Returns:
        Mapping of path (relative to ``dataset_dir``, POSIX style) to the
        redacted copy, for each WAV that carried a location.

    Raises:
        InvalidInputError: For an unknown mode or bad ``decimals``.
        DatasetError: If a WAV can't be parsed or rewritten, or there isn't
            room in ``workdir`` for a copy (a file is never uploaded
            unredacted).
    """
    import shutil

    from bioamla.audio._riffy import wav_has_location
    from bioamla.exceptions import BioamlaError

    check_coordinate_mode(mode, decimals)
    if mode == "keep":
        return {}
    base = Path(dataset_dir)
    out: dict[str, Path] = {}
    for path in _wav_paths(base):
        rel = path.relative_to(base).as_posix()
        try:
            if not wav_has_location(path):
                continue
        except BioamlaError as e:
            raise DatasetError(f"Can't check {rel} for an embedded location: {e}") from e
        Path(workdir).mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(workdir).free < path.stat().st_size * 1.05:
            raise DatasetError(
                f"Not enough free space in {workdir} for a redacted copy of {rel} "
                f"({path.stat().st_size / 1e9:.1f} GB). Set TMPDIR to a larger disk."
            )
        dest = Path(workdir) / rel
        if not redact_wav_location(path, dest, mode, decimals):
            continue
        if mode == "strip" and wav_has_location(dest):
            raise DatasetError(f"Redacted copy of {rel} still carries a location")
        out[rel] = dest
    return out


def files_to_redact(dataset_dir: str | Path, *, card: bool = False) -> list[str]:
    """
    The files whose uploaded copy a ``round`` or ``strip`` push would redact: tables
    with a location column, the ``dataset.json`` manifest, ``README.md`` when it is a
    generated card (or ``card`` says one will be written), and WAVs whose recorder
    metadata carries a position. Only headers and tables are read; nothing is written.

    Raises:
        DatasetError: If a table or WAV can't be read to check it (the push would
            fail the same way).
    """
    from bioamla.audio._riffy import wav_has_location
    from bioamla.exceptions import BioamlaError

    base = Path(dataset_dir)
    found = [
        p.relative_to(base).as_posix() for p in _tables(base) if location_columns(_read_table(p)[0])
    ]
    if (base / "dataset.json").exists():
        found.append("dataset.json")
    readme = base / "README.md"
    if card or (readme.is_file() and is_generated_card(readme)):
        found.append("README.md")
    for path in _wav_paths(base):
        rel = path.relative_to(base).as_posix()
        try:
            if wav_has_location(path):
                found.append(rel)
        except BioamlaError as e:
            raise DatasetError(f"Can't check {rel} for an embedded location: {e}") from e
    return sorted(found)


def wavs_with_location(dataset_dir: str | Path, limit: int = 200) -> list[str]:
    """
    Find WAVs whose recorder metadata carries a location (headers only).

    Checks at most ``limit`` WAVs, since one is enough to know a dataset needs
    attention. Files that can't be read are skipped.

    Returns:
        Paths relative to ``dataset_dir``.
    """
    from bioamla.audio._riffy import wav_has_location
    from bioamla.exceptions import BioamlaError

    base = Path(dataset_dir)
    found: list[str] = []
    for path in _wav_paths(base)[:limit]:
        try:
            if wav_has_location(path):
                found.append(path.relative_to(base).as_posix())
        except BioamlaError:
            continue
    return found


__all__ = [
    "COORDINATE_MODES",
    "check_coordinate_mode",
    "files_to_redact",
    "has_location_columns",
    "location_columns",
    "redact_rows",
    "redact_sites",
    "redact_wav_location",
    "redacted_audio_files",
    "redacted_dataset_files",
    "unredacted_location_files",
    "wavs_with_location",
]
