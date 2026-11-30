"""Dataset tools that sort clips by one label refuse a multi-label folder."""

import pytest

from bioamla.exceptions import DatasetError


def _folder(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "a.wav").write_bytes(b"RIFF")
    (tmp_path / "metadata.csv").write_text("file_name,labels,split\na.wav,wren;jay,train\n")
    return tmp_path


def test_partition_refuses_a_multi_label_folder(tmp_path) -> None:
    from bioamla.datasets import partition_dataset

    with pytest.raises(DatasetError, match="multi-label dataset.*partition"):
        partition_dataset(str(_folder(tmp_path)))


def test_merge_refuses_a_multi_label_folder(tmp_path) -> None:
    from bioamla.datasets import merge_datasets

    with pytest.raises(DatasetError, match="multi-label dataset.*merge"):
        merge_datasets([str(_folder(tmp_path / "src"))], str(tmp_path / "out"))


def test_merge_refuses_before_copying_anything(tmp_path) -> None:
    from bioamla.datasets import merge_datasets

    single = tmp_path / "single"
    single.mkdir()
    (single / "b.wav").write_bytes(b"RIFF")
    (single / "metadata.csv").write_text("file_name,label,split\nb.wav,wren,train\n")
    out = tmp_path / "out"
    with pytest.raises(DatasetError, match="multi-label dataset.*merge"):
        merge_datasets([str(single), str(_folder(tmp_path / "multi"))], str(out))
    assert not list(out.rglob("*.wav"))


def test_merge_refuses_a_multi_label_output_folder(tmp_path) -> None:
    from bioamla.datasets import merge_datasets

    single = tmp_path / "single"
    single.mkdir()
    (single / "b.wav").write_bytes(b"RIFF")
    (single / "metadata.csv").write_text("file_name,label,split\nb.wav,wren,train\n")
    with pytest.raises(DatasetError, match="multi-label dataset.*merge"):
        merge_datasets([str(single)], str(_folder(tmp_path / "out")))


def test_an_unreadable_metadata_csv_is_a_merge_error(tmp_path) -> None:
    from bioamla.datasets import merge_datasets
    from bioamla.exceptions import MergeError

    source = tmp_path / "src"
    (source / "metadata.csv").mkdir(parents=True)  # opening it raises IsADirectoryError
    with pytest.raises(MergeError, match="Dataset merge failed"):
        merge_datasets([str(source)], str(tmp_path / "out"))


def _multi_folder(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "metadata.csv").write_text(
        "file_name,labels,split\na.wav,wren;jay;owl,train\nb.wav,,train\nc.wav,jay,test\n"
    )
    return tmp_path


def test_stats_count_each_label_of_a_multi_label_folder(tmp_path) -> None:
    from bioamla.datasets import get_dataset_stats

    stats = get_dataset_stats(str(_multi_folder(tmp_path)))
    assert stats["categories"] == {"wren": 1, "jay": 2, "owl": 1}
    assert stats["total_files"] == 3 and stats["num_categories"] == 3
    assert stats["multi_label"] is True and stats["unlabeled"] == 1


def test_stats_of_a_single_label_folder_are_unchanged(tmp_path) -> None:
    from bioamla.datasets import get_dataset_stats

    (tmp_path / "metadata.csv").write_text("file_name,label\na.wav,wren\nb.wav,wren\n")
    stats = get_dataset_stats(str(tmp_path))
    assert stats["categories"] == {"wren": 2} and "multi_label" not in stats


def test_the_manifest_and_card_of_a_multi_label_folder(tmp_path) -> None:
    from bioamla.datasets import build_dataset_card, build_manifest_from_metadata

    manifest = build_manifest_from_metadata(str(_multi_folder(tmp_path)), name="birds")
    assert manifest.multi_label and manifest.unlabeled == 1
    assert manifest.class_counts == {"wren": 1, "jay": 2, "owl": 1}
    assert sorted(manifest.label2id) == ["jay", "owl", "wren"]
    assert manifest.file_count == 3  # clips, not the label counts' sum (4)
    card = build_dataset_card(manifest)
    assert "**Total clips/files:** 3" in card
    assert "**Multi-label:**" in card and "1 clip(s) have none" in card
    assert "| label | id | clips |" in card and "| jay | 0 | 2 |" in card


def test_an_older_manifest_without_the_counts_still_reports_files() -> None:
    from bioamla.datasets.manifest import DatasetManifest

    old = DatasetManifest.from_dict({"class_counts": {"a": 2, "b": 3}})
    assert old.file_count == 5 and not old.multi_label


def test_a_repeated_label_counts_its_clip_once(tmp_path) -> None:
    from bioamla.datasets import get_dataset_stats

    (tmp_path / "metadata.csv").write_text("file_name,labels\na.wav,jay;jay\n")
    assert get_dataset_stats(str(tmp_path))["categories"] == {"jay": 1}


def test_a_single_label_cards_total_includes_unlabeled_rows(tmp_path) -> None:
    from bioamla.datasets import build_dataset_card, build_manifest_from_metadata

    (tmp_path / "metadata.csv").write_text("file_name,label\na.wav,wren\nb.wav,\nc.wav,jay\n")
    manifest = build_manifest_from_metadata(str(tmp_path))
    assert not manifest.multi_label and manifest.unlabeled == 1
    assert manifest.class_counts == {"wren": 1, "jay": 1}
    card = build_dataset_card(manifest)
    assert "**Total clips/files:** 3" in card and "Multi-label" not in card
    assert "| label | id | count |" in card
