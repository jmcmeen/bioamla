"""Tests for HuggingFace catalog (path validation, helpers, errors; no network)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bioamla.catalogs import huggingface as hf
from bioamla.exceptions import CatalogError, InvalidInputError


class TestFolderHelpers:
    def test_count_and_size(self, tmp_path) -> None:
        (tmp_path / "a.txt").write_text("hello")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "b.txt").write_text("world!!")
        assert hf._count_files(str(tmp_path)) == 2
        assert hf._get_folder_size(str(tmp_path)) == len("hello") + len("world!!")

    def test_is_large_folder_false_for_small(self, tmp_path) -> None:
        (tmp_path / "a.txt").write_text("x")
        assert hf._is_large_folder(str(tmp_path)) is False


class TestPathValidation:
    def test_push_model_missing_path_raises(self, tmp_path) -> None:
        with pytest.raises(InvalidInputError):
            hf.push_model(str(tmp_path / "nope"), "user/repo")

    def test_push_dataset_missing_path_raises(self, tmp_path) -> None:
        with pytest.raises(InvalidInputError):
            hf.push_dataset(str(tmp_path / "nope"), "user/repo")


class TestUploadFailure:
    def test_upload_failure_raises_catalog_error(self, tmp_path, monkeypatch) -> None:
        (tmp_path / "model.bin").write_text("x")

        class FakeApi:
            def create_repo(self, **kwargs):
                pass

            def upload_folder(self, **kwargs):
                raise RuntimeError("upload boom")

            def upload_large_folder(self, **kwargs):
                raise RuntimeError("upload boom")

        monkeypatch.setattr(hf, "_get_hf_api", lambda: FakeApi())
        with pytest.raises(CatalogError):
            hf.push_model(str(tmp_path), "user/repo")

    def test_push_model_success(self, tmp_path, monkeypatch) -> None:
        (tmp_path / "model.bin").write_text("xyz")

        class FakeApi:
            def create_repo(self, **kwargs):
                pass

            def upload_folder(self, **kwargs):
                pass

        monkeypatch.setattr(hf, "_get_hf_api", lambda: FakeApi())
        result = hf.push_model(str(tmp_path), "user/repo")
        assert result.repo_id == "user/repo"
        assert result.repo_type == "model"
        assert result.url == "https://huggingface.co/user/repo"
        assert result.files_uploaded == 1


def _tiny_audio_dataset(label_column="category", class_label=False):
    """Build a tiny in-memory audio Dataset (no network)."""
    import numpy as np

    from datasets import Audio, ClassLabel, Dataset, Features, Value

    n = 16000
    rows = {
        "audio": [
            {"array": np.zeros(n, dtype=np.float32), "sampling_rate": 16000, "path": "a.wav"},
            {"array": np.ones(n, dtype=np.float32) * 0.1, "sampling_rate": 16000, "path": "b.wav"},
            {"array": np.zeros(n, dtype=np.float32), "sampling_rate": 16000, "path": "c.wav"},
        ],
        label_column: ["dog", "cat", "dog"],
    }
    label_feature = ClassLabel(names=["cat", "dog"]) if class_label else Value("string")
    if class_label:
        rows[label_column] = [label_feature.str2int(v) for v in rows[label_column]]
    features = Features({"audio": Audio(sampling_rate=16000), label_column: label_feature})
    return Dataset.from_dict(rows, features=features)


class TestPullDataset:
    def test_bad_layout_raises(self, tmp_path) -> None:
        with pytest.raises(InvalidInputError):
            hf.pull_dataset("user/ds", str(tmp_path), layout="bogus")

    @pytest.mark.usefixtures("requires_torchcodec")
    def test_materializes_audiofolder_and_metadata(self, tmp_path, monkeypatch) -> None:
        pytest.importorskip("datasets")
        import csv

        import datasets as hfds

        ds = _tiny_audio_dataset()
        monkeypatch.setattr(hfds, "load_dataset", lambda *a, **k: ds)

        result = hf.pull_dataset("user/ds", str(tmp_path / "out"), split="train")

        assert result.files_written == 3
        assert sorted(result.labels) == ["cat", "dog"]
        assert (tmp_path / "out" / "dog").is_dir()
        assert (tmp_path / "out" / "cat").is_dir()
        assert result.metadata_file is not None
        with open(result.metadata_file, newline="") as f:
            meta_rows = list(csv.DictReader(f))
        assert len(meta_rows) == 3
        assert {r["label"] for r in meta_rows} == {"cat", "dog"}
        # target is the sorted-label index
        assert {r["target"] for r in meta_rows} == {"0", "1"}

    @pytest.mark.usefixtures("requires_torchcodec")
    def test_classlabel_decoded_to_names(self, tmp_path, monkeypatch) -> None:
        pytest.importorskip("datasets")
        import datasets as hfds

        ds = _tiny_audio_dataset(class_label=True)
        monkeypatch.setattr(hfds, "load_dataset", lambda *a, **k: ds)

        result = hf.pull_dataset("user/ds", str(tmp_path / "out"), split="train")
        assert sorted(result.labels) == ["cat", "dog"]

    @pytest.mark.usefixtures("requires_torchcodec")
    def test_no_label_column_raises(self, tmp_path, monkeypatch) -> None:
        pytest.importorskip("datasets")
        import numpy as np

        import datasets as hfds
        from datasets import Audio, Dataset, Features

        ds = Dataset.from_dict(
            {
                "audio": [
                    {
                        "array": np.zeros(16000, dtype=np.float32),
                        "sampling_rate": 16000,
                        "path": "a.wav",
                    }
                ]
            },
            features=Features({"audio": Audio(sampling_rate=16000)}),
        )
        monkeypatch.setattr(hfds, "load_dataset", lambda *a, **k: ds)
        with pytest.raises(InvalidInputError):
            hf.pull_dataset("user/ds", str(tmp_path / "out"), split="train")


def _unlabeled_dataset(labels, feature):
    import numpy as np

    from datasets import Audio, Dataset, Features

    clip = {"array": np.zeros(1600, dtype=np.float32), "sampling_rate": 16000}
    return Dataset.from_dict(
        {"audio": [dict(clip, path=f"{i}.wav") for i in range(len(labels))], "code": labels},
        features=Features({"audio": Audio(sampling_rate=16000), "code": feature}),
    )


@pytest.mark.usefixtures("requires_torchcodec")
class TestPullDatasetLabels:
    def _pull(self, ds, tmp_path, monkeypatch, **kwargs):
        import datasets as hfds

        monkeypatch.setattr(hfds, "load_dataset", lambda *a, **k: ds)
        return hf.pull_dataset(
            "user/ds", str(tmp_path / "out"), split="test", label_column="code", **kwargs
        )

    def test_rows_with_no_label_are_skipped_and_counted(self, tmp_path, monkeypatch) -> None:
        import csv

        from datasets import ClassLabel

        ds = _unlabeled_dataset([0, None, 1, -1], ClassLabel(names=["wren", "jay"]))
        result = self._pull(ds, tmp_path, monkeypatch)
        assert result.files_written == 2
        assert result.labels == ["jay", "wren"]
        assert result.skipped_unlabeled == {"test": 2}
        assert not (tmp_path / "out" / "None").exists()
        with open(result.metadata_file, newline="") as f:
            names = sorted(r["file_name"] for r in csv.DictReader(f))
        # file names keep the source row index
        assert names == ["jay/000002_000002.wav", "wren/000000_000000.wav"]

    def test_empty_string_labels_are_skipped(self, tmp_path, monkeypatch) -> None:
        from datasets import Value

        ds = _unlabeled_dataset(["wren", "", "  ", None], Value("string"))
        result = self._pull(ds, tmp_path, monkeypatch)
        assert result.files_written == 1
        assert result.skipped_unlabeled == {"test": 3}

    def test_nan_labels_are_skipped(self, tmp_path, monkeypatch) -> None:
        from datasets import Value

        ds = _unlabeled_dataset([1.0, float("nan")], Value("float32"))
        result = self._pull(ds, tmp_path, monkeypatch)
        assert result.labels == ["1.0"]
        assert result.skipped_unlabeled == {"test": 1}

    def test_minus_one_is_a_label_in_a_plain_integer_column(self, tmp_path, monkeypatch) -> None:
        from datasets import Value

        result = self._pull(_unlabeled_dataset([-1, 2], Value("int64")), tmp_path, monkeypatch)
        assert sorted(result.labels) == ["-1", "2"]
        assert result.skipped_unlabeled == {}

    def test_a_split_with_no_labels_at_all_is_refused(self, tmp_path, monkeypatch) -> None:
        from datasets import ClassLabel

        ds = _unlabeled_dataset([None, None], ClassLabel(names=["wren"]))
        with pytest.raises(InvalidInputError, match="'code'.*nothing to pull"):
            self._pull(ds, tmp_path, monkeypatch)
        assert not list((tmp_path / "out").rglob("*.wav"))

    def test_a_list_valued_label_column_pulls_a_multi_label_dataset(
        self, tmp_path, monkeypatch
    ) -> None:
        import csv

        from datasets import ClassLabel, List

        ds = _unlabeled_dataset([[0], [], [0, 1]], List(ClassLabel(names=["wren", "jay"])))
        result = self._pull(ds, tmp_path, monkeypatch)
        assert result.files_written == 3 and result.skipped_unlabeled == {}
        assert result.labels == ["jay", "wren"]
        with open(result.metadata_file, newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["labels"] for r in rows] == ["wren", "", "wren;jay"]  # empty: no event
        assert all("/" not in r["file_name"] for r in rows)  # one folder, no class folders
        with pytest.raises(InvalidInputError, match="layout both or flat"):
            self._pull(ds, tmp_path / "again", monkeypatch, layout="audiofolder")

    def test_a_label_with_a_semicolon_or_no_labels_at_all_is_refused(
        self, tmp_path, monkeypatch
    ) -> None:
        from datasets import List, Value

        # Refused before any clip is written, even when the clash is in a later row.
        clash = _unlabeled_dataset([["c"], [], ["a;b", "c"]], List(Value("string")))
        with pytest.raises(InvalidInputError, match="'a;b'.*contains ';'"):
            self._pull(clash, tmp_path / "one", monkeypatch)
        assert not list((tmp_path / "one").rglob("*.wav"))
        empty = _unlabeled_dataset([[], []], List(Value("string")))
        with pytest.raises(InvalidInputError, match="every list is empty"):
            self._pull(empty, tmp_path / "two", monkeypatch)
        assert not list((tmp_path / "two").rglob("*.wav"))

    def test_a_pulled_multi_label_folder_trains_multi_label(self, tmp_path, monkeypatch) -> None:
        from bioamla.ml.training import _is_list_feature, _load_train_dataset
        from datasets import ClassLabel, List

        ds = _unlabeled_dataset([[0], [], [0, 1]], List(ClassLabel(names=["wren", "jay"])))
        result = self._pull(ds, tmp_path, monkeypatch)
        loaded, column = _load_train_dataset(result.dest, "train", "category")
        part = loaded["test"] if "test" in loaded else loaded
        assert column == "labels" and _is_list_feature(part.features["labels"])
        assert list(part["labels"]) == [["wren"], [], ["wren", "jay"]]

    def test_a_struct_label_column_is_refused_before_downloading(
        self, tmp_path, monkeypatch
    ) -> None:
        from types import SimpleNamespace

        import datasets as hfds
        from datasets import Features, Value

        feats = Features({"labels": {"name": Value("string"), "score": Value("float32")}})
        monkeypatch.setattr(
            hfds,
            "load_dataset_builder",
            lambda *a, **k: SimpleNamespace(info=SimpleNamespace(features=feats)),
        )

        def no_download(*a, **k):
            raise AssertionError("downloaded before refusing")

        monkeypatch.setattr(hfds, "load_dataset", no_download)
        with pytest.raises(InvalidInputError, match="not one label"):
            hf.pull_dataset("user/ds", str(tmp_path / "out"), label_column="labels")

    def test_a_pull_with_one_label_warns(self, tmp_path, monkeypatch, caplog) -> None:
        from datasets import Value

        ds = _unlabeled_dataset(["wren", "wren"], Value("string"))
        with caplog.at_level("WARNING"):
            result = self._pull(ds, tmp_path, monkeypatch)
        assert result.labels == ["wren"]
        assert "needs at least two" in caplog.text

    def test_a_fully_labeled_pull_reports_no_skips(self, tmp_path, monkeypatch) -> None:
        from datasets import Value

        result = self._pull(_unlabeled_dataset(["wren", "jay"], Value("string")), tmp_path,
                            monkeypatch)  # fmt: skip
        assert result.skipped_unlabeled == {}


@pytest.mark.usefixtures("requires_torchcodec")
class TestPullDatasetProvenance:
    def test_license_and_attribution_columns_are_carried(self, tmp_path, monkeypatch) -> None:
        import csv

        import numpy as np

        import datasets as hfds
        from datasets import Audio, Dataset, Features, Value

        clip = {"array": np.zeros(1600, dtype=np.float32), "sampling_rate": 16000}
        ds = Dataset.from_dict(
            {
                "recording": [dict(clip, path="a.wav"), dict(clip, path="b.wav")],
                "species": ["wren", "jay"],
                "License": ["//creativecommons.org/licenses/by-nc-sa/4.0/", None],
                "recordist": ["Ann Smith", "Bo Lee"],
                "url": ["https://xeno-canto.org/1", "https://xeno-canto.org/2"],
                "lat": [35.1, 35.2],
            },
            features=Features(
                {
                    "recording": Audio(sampling_rate=16000),
                    "species": Value("string"),
                    "License": Value("string"),
                    "recordist": Value("string"),
                    "url": Value("string"),
                    "lat": Value("float64"),
                }
            ),
        )
        monkeypatch.setattr(hfds, "load_dataset", lambda *a, **k: ds)
        result = hf.pull_dataset(
            "user/ds", str(tmp_path / "out"), split="train", label_column="species"
        )
        with open(result.metadata_file, newline="") as f:
            rows = {r["label"]: r for r in csv.DictReader(f)}
        assert rows["wren"]["license"] == "https://creativecommons.org/licenses/by-nc-sa/4.0/"
        assert rows["jay"]["license"] == ""  # a missing license stays empty
        assert rows["wren"]["attribution"] == "Ann Smith"
        assert rows["jay"]["attr_url"] == "https://xeno-canto.org/2"
        assert "lat" not in rows["wren"] and "latitude" not in rows["wren"]  # not copied

        from bioamla.datasets.licenses import _parse_license_csv

        records = {
            r["file_name"].split("/")[0]: r for r in _parse_license_csv(result.metadata_file)
        }
        assert records["wren"]["attr_id"] == "Ann Smith"
        assert records["wren"]["attr_lic"].endswith("by-nc-sa/4.0/")

    def test_provenance_values_are_made_inert(self) -> None:
        from bioamla.catalogs.huggingface import _provenance_value

        assert _provenance_value('=HYPERLINK("http://x")').startswith("'=")
        assert _provenance_value("@SUM(A1)") == "'@SUM(A1)"
        assert _provenance_value("-cmd|' /C calc'!A0") == "'-cmd|' /C calc'!A0"
        assert _provenance_value("\t=1+1") == "'=1+1"  # whitespace collapsed first
        assert _provenance_value("-2+3+cmd|' /C calc'!A0").startswith("'-2+3")
        assert _provenance_value("+1 555 0100") == "'+1 555 0100"
        assert _provenance_value("+\u0661\u0662").startswith("'")  # non-ASCII digits
        for plain in ("-", "-1", "+2.5", "Ann"):  # left as they are
            assert _provenance_value(plain) == plain
        assert _provenance_value("Ann\n# Injected heading\n---") == "Ann # Injected heading ---"
        assert _provenance_value(["Ann", None, "Bo"]) == "Ann; Bo"
        assert _provenance_value([]) == ""
        assert _provenance_value({"k": 1}) == '{"k": 1}'
        assert len(_provenance_value("x" * 2000)) == 500
        assert _provenance_value("//creativecommons.org/publicdomain/zero/1.0/").startswith(
            "https://"
        )

    def test_no_provenance_columns_no_extra_fields(self, tmp_path, monkeypatch) -> None:
        import csv

        import datasets as hfds

        monkeypatch.setattr(hfds, "load_dataset", lambda *a, **k: _tiny_audio_dataset())
        result = hf.pull_dataset("user/ds", str(tmp_path / "out"), split="train")
        with open(result.metadata_file, newline="") as f:
            assert csv.DictReader(f).fieldnames == ["file_name", "label", "target", "split"]


class _FakeRepo:
    def __init__(self, repo_id, repo_type, size):
        self.repo_id = repo_id
        self.repo_type = repo_type
        self.size_on_disk = size
        self.revisions = []


class _FakeCache:
    def __init__(self, repos):
        self.repos = repos


class TestCache:
    def _patch(self, monkeypatch):
        import huggingface_hub

        repos = [
            _FakeRepo("user/model-a", "model", 100),
            _FakeRepo("user/ds-a", "dataset", 200),
            _FakeRepo("user/ds-b", "dataset", 50),
        ]
        monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: _FakeCache(repos))

    def test_scan_filters_by_type(self, monkeypatch) -> None:
        self._patch(monkeypatch)
        assert {r.repo_id for r in hf.scan_cache(models=False, datasets=True)} == {
            "user/ds-a",
            "user/ds-b",
        }
        assert {r.repo_id for r in hf.scan_cache(models=True, datasets=False)} == {"user/model-a"}

    def test_purge_counts_and_frees(self, monkeypatch) -> None:
        self._patch(monkeypatch)
        # Fake repos have no on-disk paths, so rmtree(ignore_errors) is a safe no-op.
        result = hf.purge_cache(models=False, datasets=True)
        assert result.deleted == 2
        assert result.freed_bytes == 250
        assert result.failures == []


class TestFolderHelperLimits:
    def test_get_folder_size_short_circuits(self, tmp_path) -> None:
        (tmp_path / "a.txt").write_text("x" * 100)
        (tmp_path / "b.txt").write_text("y" * 100)
        # limit below total -> returns as soon as exceeded
        assert hf._get_folder_size(str(tmp_path), limit=50) > 50

    def test_count_files_short_circuits(self, tmp_path) -> None:
        for i in range(5):
            (tmp_path / f"f{i}.txt").write_text("x")
        assert hf._count_files(str(tmp_path), limit=2) == 3

    def test_is_large_folder_by_file_count(self, tmp_path) -> None:
        for i in range(3):
            (tmp_path / f"f{i}.txt").write_text("x")
        assert hf._is_large_folder(str(tmp_path), file_count_threshold=2) is True


class TestGetHfApi:
    def test_returns_hf_api_instance(self) -> None:
        pytest.importorskip("huggingface_hub")
        from huggingface_hub import HfApi

        assert isinstance(hf._get_hf_api(), HfApi)


class TestColumnDetection:
    def test_audio_column_override_missing_raises(self) -> None:
        pytest.importorskip("datasets")
        with pytest.raises(InvalidInputError):
            hf._detect_audio_column({"label": object()}, "nope")

    def test_audio_column_override_present(self) -> None:
        pytest.importorskip("datasets")
        from datasets import Audio

        features = {"sound": Audio(), "label": object()}
        assert hf._detect_audio_column(features, "sound") == "sound"

    def test_label_column_override_missing_raises(self) -> None:
        pytest.importorskip("datasets")
        with pytest.raises(InvalidInputError):
            hf._detect_label_column({"a": object()}, "nope")

    def test_label_column_override_present(self) -> None:
        pytest.importorskip("datasets")
        assert hf._detect_label_column({"mylabel": object()}, "mylabel") == "mylabel"


class TestExtractAudio:
    def test_dict_form(self) -> None:
        import numpy as np

        cell = {"array": np.zeros(4), "sampling_rate": 16000, "path": "a.wav"}
        array, sr, path = hf._extract_audio(cell)
        assert sr == 16000
        assert path == "a.wav"

    def test_torchcodec_form(self) -> None:
        import numpy as np

        class _Samples:
            data = type("T", (), {"numpy": lambda self: np.ones((2, 8))})()
            sample_rate = 22050

        class _Decoder:
            def get_all_samples(self):
                return _Samples()

        array, sr, path = hf._extract_audio(_Decoder())
        assert sr == 22050
        assert path is None
        assert array.ndim == 1  # stereo averaged to mono

    def test_unrecognized_raises(self) -> None:
        with pytest.raises(InvalidInputError):
            hf._extract_audio(12345)


class TestLoadHubDataset:
    """A ``config`` that is a folder of the repository, not a config (#383)."""

    REPO_FILES = [
        "README.md",
        "HSN/train-00000-of-00002.parquet",
        "HSN/train-00001-of-00002.parquet",
        "HSN/test-00000-of-00001.parquet",
        "HSN/test_5s-00000-of-00001.parquet",
        "HSN/notes/extra.parquet",
        "NBP/train-00000-of-00001.parquet",
        "INCT4/INCT4_20190101_000000.wav",
        "INCT4/INCT4_20190101_001500.WAV",
        "INCT4/selections_1.txt",
        "INCT4/selections_2.txt",
        "INCT4/selections_3.txt",
        "INCT41/other.wav",
        "INCT17/night/rec.flac",
        "docs/readme.txt",
    ]

    @pytest.fixture
    def hub(self, monkeypatch):
        """A repo with subset folders and no configs; records the load_dataset calls."""
        pytest.importorskip("datasets")
        import datasets as hfds

        calls = []

        def load_dataset(repo_id, name=None, **kwargs):
            calls.append((repo_id, name, kwargs))
            if name is not None:
                raise ValueError(f"BuilderConfig {name!r} not found. Available: ['default']")
            return "DS"

        api = MagicMock()
        api.list_repo_files.return_value = self.REPO_FILES
        monkeypatch.setattr(hfds, "load_dataset", load_dataset)
        monkeypatch.setattr(hf, "_get_hf_api", lambda: api)
        return calls

    def test_real_config_is_passed_through(self, monkeypatch) -> None:
        pytest.importorskip("datasets")
        import datasets as hfds

        ld = MagicMock(return_value="DS")
        monkeypatch.setattr(hfds, "load_dataset", ld)
        monkeypatch.setattr(hf, "_get_hf_api", MagicMock(side_effect=AssertionError("no listing")))

        assert hf.load_hub_dataset("user/ds", "clean", split="train") == "DS"
        ld.assert_called_once_with("user/ds", "clean", split="train")

    def test_folder_loads_only_the_asked_split(self, hub) -> None:
        assert hf.load_hub_dataset("user/ds", "HSN", split="train") == "DS"

        assert hub[-1] == (
            "user/ds",
            None,
            {
                "data_files": {
                    "train": [
                        "HSN/train-00000-of-00002.parquet",
                        "HSN/train-00001-of-00002.parquet",
                    ]
                },
                "split": "train",
            },
        )

    @pytest.mark.parametrize(
        ("expression", "splits"),
        [("train[:100]", ["train"]), ("train+test_5s", ["test_5s", "train"])],
    )
    def test_split_expressions_pick_their_splits_files(self, hub, expression, splits) -> None:
        hf.load_hub_dataset("user/ds", "HSN", split=expression)

        assert sorted(hub[-1][2]["data_files"]) == splits
        assert hub[-1][2]["split"] == expression

    def test_folder_without_a_split_loads_every_split(self, hub) -> None:
        hf.load_hub_dataset("user/ds", "HSN")

        data_files = hub[-1][2]["data_files"]
        assert sorted(data_files) == ["test", "test_5s", "train"]
        assert data_files["test_5s"] == ["HSN/test_5s-00000-of-00001.parquet"]
        assert hub[-1][2]["split"] is None

    def test_folder_without_the_split_lists_its_splits(self, hub) -> None:
        with pytest.raises(
            CatalogError, match=r"no split 'validation'.*'test', 'test_5s', 'train'"
        ):
            hf.load_hub_dataset("user/ds", "HSN", split="validation")

    def test_a_folder_of_audio_files_loads_with_audiofolder(self, hub) -> None:
        assert hf.load_hub_dataset("user/ds", "INCT4", split="train") == "DS"
        builder, _, kwargs = hub[-1]
        assert builder == "audiofolder"  # by name, though .txt files outnumber the audio
        assert kwargs == {
            "data_files": {
                "train": [
                    "hf://datasets/user/ds/INCT4/INCT4_20190101_000000.wav",
                    "hf://datasets/user/ds/INCT4/INCT4_20190101_001500.WAV",
                ]
            },
            "split": "train",
        }  # INCT41/ is another folder
        hf.load_hub_dataset("user/ds", "INCT17/")  # audio in a subfolder; trailing slash
        assert hub[-1][2]["data_files"] == {
            "train": ["hf://datasets/user/ds/INCT17/night/rec.flac"]
        }

    def test_a_folder_without_audio_or_parquet_keeps_the_datasets_error(self, hub) -> None:
        with pytest.raises(ValueError, match="BuilderConfig 'docs' not found"):
            hf.load_hub_dataset("user/ds", "docs", split="train")

    def test_neither_config_nor_folder_keeps_the_datasets_error(self, hub) -> None:
        with pytest.raises(ValueError, match="BuilderConfig 'XYZ' not found"):
            hf.load_hub_dataset("user/ds", "XYZ", split="train")
        assert len(hub) == 1

    def test_other_errors_are_not_retried(self, monkeypatch) -> None:
        pytest.importorskip("datasets")
        import datasets as hfds

        monkeypatch.setattr(hfds, "load_dataset", MagicMock(side_effect=ValueError("bad split")))
        monkeypatch.setattr(hf, "_get_hf_api", MagicMock(side_effect=AssertionError("no listing")))
        with pytest.raises(ValueError, match="bad split"):
            hf.load_hub_dataset("user/ds", "HSN", split="train")

    def test_script_based_repo_is_a_catalog_error_with_advice(self, monkeypatch) -> None:
        pytest.importorskip("datasets")
        import datasets as hfds

        failure = RuntimeError("Dataset scripts are no longer supported, but found loader.py")
        monkeypatch.setattr(hfds, "load_dataset", MagicMock(side_effect=failure))

        with pytest.raises(CatalogError, match="user/ds loads through a dataset script") as raised:
            hf.load_hub_dataset("user/ds", split="train")
        assert "BirdSet" not in str(raised.value)

    def test_pull_dataset_loads_through_it(self, tmp_path, monkeypatch) -> None:
        pytest.importorskip("datasets")
        seen = MagicMock(side_effect=RuntimeError("stop here"))
        monkeypatch.setattr(hf, "load_hub_dataset", seen)

        with pytest.raises(CatalogError, match="stop here"):
            hf.pull_dataset("user/ds", str(tmp_path), config="HSN", split="train")
        seen.assert_called_once_with("user/ds", "HSN", split="train")

    @pytest.mark.parametrize(
        ("name", "split"),
        [
            ("train-00000-of-00008.parquet", "train"),
            ("HSN/test_5s-00001-of-00004.parquet", "test_5s"),
            ("data/validation.parquet", "validation"),
            ("anything.parquet", "anything"),
        ],
    )
    def test_parquet_split_name(self, name, split) -> None:
        assert hf.parquet_split_name(name) == split


def test_example_dataset_ids_in_docstrings_are_the_ones_the_examples_use() -> None:
    """``ashraq/esc-50`` (with a hyphen) is not a repository; the examples pull ``ashraq/esc50``."""
    repo = Path(__file__).parents[2]
    sources = [*(repo / "src" / "bioamla").rglob("*.py"), *(repo / "examples").glob("*.sh")]
    assert sources
    wrong = [str(f) for f in sources if "ashraq/esc-50" in f.read_text(encoding="utf-8")]
    assert wrong == []


class TestPullDatasetFailures:
    def test_load_failure_raises_catalog_error(self, tmp_path, monkeypatch) -> None:
        pytest.importorskip("datasets")
        import datasets as hfds

        def boom(*a, **k):
            raise RuntimeError("404")

        monkeypatch.setattr(hfds, "load_dataset", boom)
        with pytest.raises(CatalogError):
            hf.pull_dataset("user/ds", str(tmp_path), split="train")

    @pytest.mark.usefixtures("requires_torchcodec")
    def test_materialize_failure_raises_catalog_error(self, tmp_path, monkeypatch) -> None:
        pytest.importorskip("datasets")
        import numpy as np

        import datasets as hfds
        from datasets import Audio, Dataset, Features, Value

        ds = Dataset.from_dict(
            {
                "audio": [
                    {
                        "array": np.zeros(16000, dtype=np.float32),
                        "sampling_rate": 16000,
                        "path": "a.wav",
                    }
                ],
                "label": ["dog"],
            },
            features=Features({"audio": Audio(sampling_rate=16000), "label": Value("string")}),
        )
        monkeypatch.setattr(hfds, "load_dataset", lambda *a, **k: ds)

        def boom(*a, **k):
            raise RuntimeError("save failed")

        # save_audio is imported inside pull_dataset from bioamla.audio.
        monkeypatch.setattr("bioamla.audio.save_audio", boom)
        with pytest.raises(CatalogError):
            hf.pull_dataset("user/ds", str(tmp_path / "out"), split="train")


class _FakeRevision:
    def __init__(self, path):
        self.snapshot_path = path


class _FakeRepoWithRevisions:
    def __init__(self, repo_id, repo_type, size, revisions=None):
        self.repo_id = repo_id
        self.repo_type = repo_type
        self.size_on_disk = size
        self.revisions = revisions or []


class TestPurgeFailure:
    def test_per_repo_failure_recorded(self, monkeypatch) -> None:
        import huggingface_hub

        repo = _FakeRepoWithRevisions("user/ds", "dataset", 100, revisions=[_FakeRevision("/x")])
        monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: _FakeCache([repo]))

        # Make revision iteration raise to hit the failure branch.
        def boom(path, ignore_errors=False):
            raise RuntimeError("rmtree boom")

        monkeypatch.setattr("shutil.rmtree", boom)
        result = hf.purge_cache(models=False, datasets=True)
        assert result.deleted == 0
        assert result.failures
