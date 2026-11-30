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
