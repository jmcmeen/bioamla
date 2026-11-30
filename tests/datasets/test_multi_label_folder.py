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
