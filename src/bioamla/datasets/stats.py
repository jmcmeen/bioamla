"""Compute simple statistics for a dataset from its metadata CSV."""

from __future__ import annotations

import csv
import logging
from collections import Counter
from typing import Any

from bioamla.exceptions import DatasetError, NotFoundError

logger = logging.getLogger(__name__)


def get_dataset_stats(
    dataset_path: str,
    metadata_filename: str = "metadata.csv",
) -> dict[str, Any]:
    """Compute statistics for a dataset from its metadata CSV.

    Args:
        dataset_path: Path to the dataset directory, or to its metadata CSV
            (then ``metadata_filename`` is ignored).
        metadata_filename: Name of the metadata CSV file.

    Returns:
        Dict with ``total_files``, ``categories`` (label->count), ``licenses``
        (license->count), ``splits`` (split->count), ``num_categories`` and
        ``num_licenses``. For a multi-label dataset (a ``labels`` column, each clip's
        labels joined with ``;``), ``categories`` counts the clips holding each
        label, and ``multi_label`` (True) and ``unlabeled`` (clips with no label)
        are added.

    Raises:
        NotFoundError: If the metadata CSV is missing.
        DatasetError: If the metadata cannot be read.
    """
    from bioamla.datasets._metadata import is_multi_label, resolve_metadata_path, row_labels

    metadata_path = resolve_metadata_path(dataset_path, metadata_filename)
    if not metadata_path.exists():
        raise NotFoundError(f"Metadata file not found: {metadata_path}")

    try:
        with open(metadata_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            multi = is_multi_label(reader.fieldnames)
    except OSError as e:
        raise DatasetError(f"Failed to read dataset metadata {metadata_path}: {e}") from e

    categories: Counter = Counter()
    licenses: Counter = Counter()
    splits: Counter = Counter()

    unlabeled = 0
    for row in rows:
        # The canonical ``label`` column, falling back to legacy ``category``; or a
        # multi-label CSV's ``labels``.
        labels = row_labels(row, multi)
        categories.update(labels)
        unlabeled += not labels
        if row.get("license"):
            licenses[row["license"]] += 1
        if row.get("split"):
            splits[row["split"]] += 1

    stats: dict[str, Any] = {
        "total_files": len(rows),
        "categories": dict(categories),
        "licenses": dict(licenses),
        "splits": dict(splits),
        "num_categories": len(categories),
        "num_licenses": len(licenses),
    }
    if multi:
        stats["multi_label"] = True
        stats["unlabeled"] = unlabeled
    return stats
