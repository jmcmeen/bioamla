"""Tests for the train_ast library function (network-free units).

Full fine-tuning needs a pretrained AST checkpoint (large download), so it is
not exercised here; these cover the parameter validation and dataset-resolution
logic that run before any model is loaded.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from bioamla.exceptions import TrainingError

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")
pytest.importorskip("transformers")


class TestValidateAugmentation:
    def test_inverted_range_raises(self) -> None:
        pytest.importorskip("audiomentations")
        from bioamla.datasets.augmentation import WaveformAugmentationConfig
        from bioamla.ml.training import _validate_augmentation

        cfg = WaveformAugmentationConfig(add_noise=True, noise_min_snr=30.0, noise_max_snr=10.0)
        with pytest.raises(TrainingError):
            _validate_augmentation(cfg)

    def test_valid_ranges_pass(self) -> None:
        from bioamla.datasets.augmentation import WaveformAugmentationConfig
        from bioamla.ml.training import _validate_augmentation

        _validate_augmentation(WaveformAugmentationConfig())  # defaults are valid

    def test_inverted_range_ignored_when_layer_disabled(self) -> None:
        from bioamla.datasets.augmentation import WaveformAugmentationConfig
        from bioamla.ml.training import _validate_augmentation

        # add_noise is off, so its inverted SNR range is not a misconfiguration.
        _validate_augmentation(WaveformAugmentationConfig(noise_min_snr=30.0, noise_max_snr=10.0))


class TestLoadCsvDataset:
    def test_missing_file_column_raises(self, tmp_path) -> None:
        pytest.importorskip("datasets")
        import pandas as pd

        from bioamla.ml.training import _load_csv_dataset

        csv = tmp_path / "meta.csv"
        pd.DataFrame({"label": ["a"], "notafile": ["x.wav"]}).to_csv(csv, index=False)
        with pytest.raises(TrainingError, match="file column"):
            _load_csv_dataset(csv, "category")

    def test_missing_label_column_raises(self, tmp_path) -> None:
        pytest.importorskip("datasets")
        import pandas as pd

        from bioamla.ml.training import _load_csv_dataset

        csv = tmp_path / "meta.csv"
        pd.DataFrame({"file_name": ["x.wav"], "notalabel": ["a"]}).to_csv(csv, index=False)
        with pytest.raises(TrainingError, match="label column"):
            _load_csv_dataset(csv, "category")

    def test_resolves_paths_and_columns(self, tmp_path) -> None:
        import pandas as pd

        from bioamla.ml.training import _load_csv_dataset

        csv = tmp_path / "meta.csv"
        pd.DataFrame({"filename": ["a.wav", "b.wav"], "species": ["x", "y"]}).to_csv(
            csv, index=False
        )
        with patch(
            "bioamla.ml.training._dataframe_to_ast_dataset", return_value=("DS", False)
        ) as conv:
            ds, label_col = _load_csv_dataset(csv, "category")
        assert ds == "DS"
        assert label_col == "species"
        # absolute audio path was built relative to the csv dir
        passed_df = conv.call_args[0][0]
        assert passed_df["audio"].iloc[0] == str(tmp_path / "a.wav")

    def test_fixed_split_logs(self, tmp_path) -> None:
        import pandas as pd

        from bioamla.ml.training import _load_csv_dataset

        csv = tmp_path / "meta.csv"
        pd.DataFrame({"file_name": ["a.wav"], "label": ["x"]}).to_csv(csv, index=False)
        fake_dd = {"train": [1], "test": [2]}
        with patch("bioamla.ml.training._dataframe_to_ast_dataset", return_value=(fake_dd, True)):
            ds, label_col = _load_csv_dataset(csv, "category")
        assert ds is fake_dd


class TestLoadPartitionedDirectory:
    """A dataset dir with a metadata.csv (post-partition) loads via the CSV."""

    def test_directory_with_metadata_honors_split(self, tmp_path) -> None:
        pytest.importorskip("datasets")
        import csv

        import numpy as np
        import soundfile as sf

        from bioamla.ml.training import _load_train_dataset
        from datasets import DatasetDict

        # Mirror `dataset partition --mode subdirs`: data/<split>/<label>/*.wav + metadata.csv.
        root = tmp_path / "data"
        rows = []
        for split in ("train", "test"):
            for label in ("frog", "bird"):
                d = root / split / label
                d.mkdir(parents=True)
                rel = f"{split}/{label}/clip.wav"
                sf.write(str(root / rel), np.zeros(16000, dtype="float32"), 16000)
                rows.append({"file_name": rel, "label": label, "split": split})
        with open(root / "metadata.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file_name", "label", "split"])
            w.writeheader()
            w.writerows(rows)

        dataset, label_col = _load_train_dataset(str(root), "train", "category")
        assert label_col == "label"
        assert isinstance(dataset, DatasetDict)
        assert set(dataset.keys()) >= {"train", "test"}
        assert len(dataset["train"]) == 2 and len(dataset["test"]) == 2


class TestASTCheckpointLoading:
    """Guard that the pretrained AST encoder actually loads (transformers >= 5.10.2).

    transformers 5.x renamed AST's modules (encoder.layer.N.attention.attention.query
    -> layers.N.attention.q_proj) and ships a key-conversion for the old Hub
    checkpoints. If a future bump drops that conversion, fine-tuning would silently
    train a random encoder — this catches it without downloading the real checkpoint.
    """

    def test_old_format_checkpoint_loads_clean(self, tmp_path) -> None:
        torch = pytest.importorskip("torch")
        pytest.importorskip("transformers")
        import safetensors.torch as st
        from transformers import ASTConfig, ASTForAudioClassification

        cfg = ASTConfig(
            num_hidden_layers=2,
            hidden_size=32,
            num_attention_heads=2,
            intermediate_size=64,
            num_mel_bins=16,
            max_length=32,
            patch_size=16,
            frequency_stride=16,
            time_stride=16,
            num_labels=5,
        )
        torch.manual_seed(0)
        model = ASTForAudioClassification(cfg)
        new_sd = model.state_dict()

        # Rewrite to the legacy MIT checkpoint key layout.
        def new_to_old(k: str) -> str:
            k = k.replace(
                "audio_spectrogram_transformer.layers.",
                "audio_spectrogram_transformer.encoder.layer.",
            )
            k = k.replace(".attention.q_proj.", ".attention.attention.query.")
            k = k.replace(".attention.k_proj.", ".attention.attention.key.")
            k = k.replace(".attention.v_proj.", ".attention.attention.value.")
            k = k.replace(".attention.o_proj.", ".attention.output.dense.")
            k = k.replace(".mlp.fc1.", ".intermediate.dense.")
            k = k.replace(".mlp.fc2.", ".output.dense.")
            return k

        ckpt = tmp_path / "legacy"
        ckpt.mkdir()
        st.save_file(
            {new_to_old(k): v for k, v in new_sd.items()},
            str(ckpt / "model.safetensors"),
            metadata={"format": "pt"},
        )
        cfg.save_pretrained(ckpt)

        loaded, info = ASTForAudioClassification.from_pretrained(ckpt, output_loading_info=True)
        assert len(info["missing_keys"]) == 0
        assert len(info["unexpected_keys"]) == 0
        assert torch.allclose(
            loaded.audio_spectrogram_transformer.layers[0].attention.q_proj.weight,
            new_sd["audio_spectrogram_transformer.layers.0.attention.q_proj.weight"],
        )


class TestTrainConfigOverlay:
    """Training options: explicit value > config file > built-in default."""

    def _write_config(self, tmp_path):
        cfg = tmp_path / "train.toml"
        cfg.write_text(
            "[models]\n"
            'default_ast_model = "cfg/model"\n\n'
            "[training]\n"
            "learning_rate = 1e-4\n"
            "epochs = 20\n"
            "batch_size = 32\n"
            'report_to = "mlflow"\n'
        )
        return str(cfg)

    def test_no_config_path_gives_defaults_and_explicit_values(self) -> None:
        from bioamla.ml.train_config import AST_TRAIN_DEFAULTS, resolve_train_options

        out = resolve_train_options({"num_train_epochs": 3})
        assert out == {**AST_TRAIN_DEFAULTS, "num_train_epochs": 3}

    def test_dry_run_checks_the_eval_split(self, tmp_path) -> None:
        from bioamla.exceptions import InvalidInputError
        from bioamla.ml.train_config import check_train_options

        csv = tmp_path / "meta.csv"
        csv.write_text("file_name,label\na.wav,frog\n")
        with pytest.raises(InvalidInputError, match="no named splits"):
            check_train_options(str(csv), {"eval_split": "test"})
        with pytest.raises(InvalidInputError, match="is the training split"):
            check_train_options("owner/ds", {"eval_split": "train"})
        plan = check_train_options("owner/ds", {"eval_split": "test"})
        assert plan.options["eval_split"] == "test"

    def test_event_column_reaches_train_ast(self) -> None:
        from bioamla.ml.train_config import train_ast_from_options

        with patch("bioamla.ml.training.train_ast") as train:
            train_ast_from_options("owner/ds", {"event_column": "detected_events"})
        assert train.call_args.kwargs["event_column"] == "detected_events"

    def test_multi_label_reaches_train_ast(self) -> None:
        from bioamla.ml.train_config import train_ast_from_options

        with patch("bioamla.ml.training.train_ast") as train:
            train_ast_from_options("owner/ds", {"multi_label": True})
        assert train.call_args.kwargs["multi_label"] is True

    def test_audio_column_reaches_train_ast(self) -> None:
        from bioamla.ml.train_config import train_ast_from_options

        with patch("bioamla.ml.training.train_ast") as train:
            train_ast_from_options("owner/ds", {"audio_column": "recording"})
        assert train.call_args.kwargs["audio_column"] == "recording"

    def test_eval_split_reaches_train_ast(self) -> None:
        from bioamla.ml.train_config import train_ast_from_options

        with patch("bioamla.ml.training.train_ast") as train:
            train_ast_from_options("owner/ds", {"eval_split": "validation"})
        assert train.call_args.kwargs["eval_split"] == "validation"

    def test_config_fills_unset_options(self, tmp_path) -> None:
        from bioamla.ml.train_config import resolve_train_options

        out = resolve_train_options({}, self._write_config(tmp_path))
        assert out["base_model"] == "cfg/model"
        assert out["learning_rate"] == 1e-4
        assert out["num_train_epochs"] == 20  # epochs -> num_train_epochs
        assert out["per_device_train_batch_size"] == 32  # batch_size -> ...
        assert out["report_to"] == "mlflow"  # config overrides the tensorboard default
        assert out["eval_steps"] == 1  # not in the config -> default

    def test_explicit_option_overrides_config(self, tmp_path) -> None:
        from bioamla.ml.train_config import resolve_train_options

        cfg = self._write_config(tmp_path)
        out = resolve_train_options({"num_train_epochs": 3, "learning_rate": 9e-5}, cfg)
        assert out["num_train_epochs"] == 3  # explicit wins over config's 20
        assert out["learning_rate"] == 9e-5  # explicit wins over config's 1e-4
        assert out["per_device_train_batch_size"] == 32  # unset -> config wins

    def test_unknown_option_is_an_error(self) -> None:
        from bioamla.exceptions import InvalidInputError
        from bioamla.ml.train_config import resolve_train_options

        with pytest.raises(InvalidInputError, match="Unknown training options: epochs"):
            resolve_train_options({"epochs": 3})

    def test_cli_defaults_match_the_library(self) -> None:
        """`ast train --help` shows the library's defaults (the CLI can't import them)."""
        from bioamla.cli.commands.models import ast_train
        from bioamla.ml.train_config import AST_TRAIN_DEFAULTS

        shown = {p.name: p.default for p in ast_train.params}
        for name, default in AST_TRAIN_DEFAULTS.items():
            assert shown[name] == default, name


class TestLoadDirectoryDataset:
    def test_subdirs_without_audio_raises(self, tmp_path) -> None:
        pytest.importorskip("datasets")
        from bioamla.ml.training import _load_directory_dataset

        (tmp_path / "classA").mkdir()
        (tmp_path / "classA" / "notes.txt").write_text("x")
        with pytest.raises(TrainingError):
            _load_directory_dataset(tmp_path, str(tmp_path), "train", "category")

    def test_empty_directory_raises(self, tmp_path) -> None:
        pytest.importorskip("datasets")
        from bioamla.ml.training import _load_directory_dataset

        with pytest.raises(TrainingError):
            _load_directory_dataset(tmp_path, str(tmp_path), "train", "category")

    def test_class_folders(self, tmp_path) -> None:
        from bioamla.ml.training import _load_directory_dataset

        for label, names in (("frog", ["a.wav", "nested/b.flac"]), ("toad", ["c.wav"])):
            for name in names:
                (tmp_path / label / name).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / label / name).write_bytes(b"RIFF....")
        (tmp_path / "toad" / "notes.txt").write_text("not audio")
        ds, col = _load_directory_dataset(tmp_path, str(tmp_path), "train", "category")
        assert col == "label"
        # Class names come from the folders, paths stay plain (decoded by bioamla).
        assert ds["label"] == ["frog", "frog", "toad"]
        assert [Path(p).name for p in ds["audio"]] == ["a.wav", "b.flac", "c.wav"]
        assert ds.features["audio"].dtype in (
            "string",
            "large_string",
        )  # pandas 3 gives large_string

    def test_class_folders_with_only_nested_audio(self, tmp_path) -> None:
        from bioamla.ml.training import _load_directory_dataset

        for label in ("frog", "toad"):
            (tmp_path / label / "site1").mkdir(parents=True)
            (tmp_path / label / "site1" / "a.wav").write_bytes(b"RIFF....")
        ds, _ = _load_directory_dataset(tmp_path, str(tmp_path), "train", "category")
        assert ds["label"] == ["frog", "toad"]

    def test_split_folders_become_a_fixed_split(self, tmp_path) -> None:
        from bioamla.ml.training import _load_directory_dataset
        from datasets import DatasetDict

        for split, label, name in (("train", "frog", "a"), ("train", "toad", "b"),
                                   ("test", "frog", "c"), ("test", "toad", "d")):  # fmt: skip
            (tmp_path / split / label).mkdir(parents=True, exist_ok=True)
            (tmp_path / split / label / f"{name}.wav").write_bytes(b"RIFF....")
        ds, col = _load_directory_dataset(tmp_path, str(tmp_path), "train", "category")
        assert isinstance(ds, DatasetDict) and set(ds) == {"train", "test"}
        assert ds["train"]["label"] == ["frog", "toad"] and len(ds["test"]) == 2

    def test_csv_in_directory_hint(self, tmp_path) -> None:
        from bioamla.ml.training import _load_directory_dataset

        (tmp_path / "data.csv").write_text("x")
        with pytest.raises(TrainingError, match="specify the CSV directly"):
            _load_directory_dataset(tmp_path, str(tmp_path), "train", "category")


# ---------------------------------------------------------------------------
# Dataset helpers (real, tiny HF datasets)
# ---------------------------------------------------------------------------


class TestDataframeToAstDataset:
    def test_no_split_column_returns_flat(self) -> None:
        import pandas as pd

        from bioamla.ml.training import _dataframe_to_ast_dataset
        from datasets import Dataset

        df = pd.DataFrame({"audio": ["a.wav", "b.wav"], "label": ["x", "y"]})
        ds, used = _dataframe_to_ast_dataset(df, "label")
        assert used is False
        assert isinstance(ds, Dataset)

    def test_unrecognized_split_falls_back_to_flat(self) -> None:
        import pandas as pd

        from bioamla.ml.training import _dataframe_to_ast_dataset
        from datasets import Dataset

        df = pd.DataFrame({"audio": ["a.wav"], "label": ["x"], "split": ["weird-unknown"]})
        ds, used = _dataframe_to_ast_dataset(df, "label")
        assert used is False
        assert isinstance(ds, Dataset)

    def test_fixed_split_returns_dict(self) -> None:
        import pandas as pd

        from bioamla.ml.training import _dataframe_to_ast_dataset
        from datasets import DatasetDict

        df = pd.DataFrame(
            {
                "audio": ["a.wav", "b.wav"],
                "label": ["x", "y"],
                "split": ["train", "test"],
            }
        )
        ds, used = _dataframe_to_ast_dataset(df, "label")
        assert used is True
        assert isinstance(ds, DatasetDict)
        assert set(ds.keys()) == {"train", "test"}

    def test_validation_promoted_to_test(self) -> None:
        import pandas as pd

        from bioamla.ml.training import _dataframe_to_ast_dataset

        df = pd.DataFrame(
            {
                "audio": ["a.wav", "b.wav"],
                "label": ["x", "y"],
                "split": ["train", "val"],
            }
        )
        ds, used = _dataframe_to_ast_dataset(df, "label")
        assert used is True
        # Kept by name; train_ast evaluates on it when there's no test split.
        assert set(ds.keys()) == {"train", "validation"}


class TestEventWindows:
    def test_the_window_is_centred_on_an_event(self) -> None:
        from bioamla.ml.training import event_window_start

        assert event_window_start([[20.0, 22.0]], 10.0) == 16.0
        assert event_window_start([[1.0, 2.0]], 10.0) == 0.0  # clipped at the start
        assert event_window_start([], 10.0) == 0.0
        assert event_window_start(None, 10.0) == 0.0
        assert event_window_start([[20.0, 22.0]], None) == 0.0
        assert event_window_start([["x"], [5.0], [30.0, 32.0]], 10.0) == 26.0  # bad ones skipped
        picks = {event_window_start([[10, 12], [40, 42]], 10.0, random=True) for _ in range(50)}
        assert picks == {6.0, 36.0}
        import numpy as np

        assert event_window_start(np.array([[20.0, 22.0]]), 10.0) == 16.0  # Arrow gives numpy
        assert event_window_start([[float("inf"), float("inf")]], 10.0) == 0.0

    def test_no_usable_events_is_warned_about(self, caplog) -> None:
        from bioamla.ml.training import _check_event_column
        from datasets import Dataset

        flat = Dataset.from_dict({"audio": ["a", "b"], "events": [[1.0, 2.0], [3.0, 4.0]]})
        with caplog.at_level("WARNING", logger="bioamla.ml.training"):
            _check_event_column(flat, "events")  # a flat pair per row: no [start, end] lists
        assert "No row has a usable" in caplog.text

    def test_the_event_column_is_checked(self) -> None:
        from bioamla.ml.training import _check_event_column
        from datasets import Dataset, DatasetDict

        ok = Dataset.from_dict({"audio": ["a"], "events": [[[1.0, 2.0]]]})
        _check_event_column(DatasetDict(train=ok, test=ok), "events")
        with pytest.raises(TrainingError, match="No event column 'nope'"):
            _check_event_column(ok, "nope")
        flat = Dataset.from_dict({"audio": ["a"], "events": [3.0]})
        with pytest.raises(TrainingError, match="not a list of"):
            _check_event_column(flat, "events")


class TestMultiLabel:
    def test_metrics(self) -> None:
        import numpy as np

        from bioamla.ml.training import multi_label_metrics

        # 3 rows, 3 classes; class 2 never occurs (left out of cmAP and AUROC).
        truth = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
        logits = np.array([[5.0, -5.0, -5.0], [-5.0, 5.0, -5.0], [-5.0, -5.0, -5.0]])
        m = multi_label_metrics(logits, truth)
        assert m["accuracy"] == 1.0  # every label set exactly right, the empty one too
        assert m["cmap"] == 1.0 and m["auroc"] == 1.0
        assert m["f1_micro"] == 1.0
        wrong = multi_label_metrics(-logits, truth)
        assert wrong["accuracy"] == 0.0 and wrong["cmap"] < 1.0
        # Confident logits don't tie (the sigmoid would round both to 1.0).
        sat = multi_label_metrics(np.array([[40.0], [38.0]]), np.array([[1.0], [0.0]]))
        assert sat["cmap"] == 1.0
        # A class absent from both truth and predictions doesn't drag macro F1 down.
        assert m["f1_macro"] == 1.0
        for bad in (0.0, 1.0):
            with pytest.raises(TrainingError, match="between 0 and 1"):
                multi_label_metrics(logits, truth, threshold=bad)
        # The threshold is a sigmoid score: a logit of 1.0 (score 0.73) counts at 0.7,
        # not at 0.8.
        one = np.array([[1.0]]), np.array([[1.0]])
        assert multi_label_metrics(*one, threshold=0.7)["f1_micro"] == 1.0
        assert multi_label_metrics(*one, threshold=0.8)["f1_micro"] == 0.0

    def test_label_ids_from_class_label_lists(self) -> None:
        from bioamla.ml.training import _multi_hot, _multi_label_ids
        from datasets import ClassLabel, Dataset, Features, List, Value

        ds = Dataset.from_dict(
            {"audio": ["a", "b", "c"], "birds": [[0, 2], [], [1]]},
            features=Features(
                {"audio": Value("string"), "birds": List(ClassLabel(names=["jay", "owl", "wren"]))}
            ),
        )
        names, to_id = _multi_label_ids(ds, "birds")
        assert names == ["jay", "owl", "wren"]
        assert _multi_hot([0, 2], to_id, 3) == [1.0, 0.0, 1.0]
        assert _multi_hot([], to_id, 3) == [0.0, 0.0, 0.0]

    def test_label_ids_from_string_lists_and_the_two_class_check(self) -> None:
        from bioamla.ml.training import _multi_label_ids
        from datasets import Dataset

        ds = Dataset.from_dict({"audio": ["a", "b"], "tags": [["wren", "jay"], None]})
        assert _multi_label_ids(ds, "tags")[0] == ["jay", "wren"]
        one = Dataset.from_dict({"audio": ["a", "b"], "tags": [["wren"], []]})
        with pytest.raises(TrainingError, match="holds only 'wren'"):
            _multi_label_ids(one, "tags")
        ints = Dataset.from_dict({"audio": ["a", "b"], "tags": [[10, 2], [1]]})
        assert _multi_label_ids(ints, "tags")[0] == ["1", "2", "10"]  # numbers sort as numbers

    def test_a_class_name_with_a_semicolon_is_refused(self) -> None:
        from bioamla.ml.training import _multi_label_ids
        from datasets import Dataset

        ds = Dataset.from_dict({"audio": ["a", "b"], "tags": [["wren;song"], ["jay"]]})
        with pytest.raises(TrainingError, match="'wren;song'.*contains ';'"):
            _multi_label_ids(ds, "tags")


class TestMultiLabelCsv:
    def test_a_labels_column_is_read_as_lists(self, tmp_path) -> None:
        from bioamla.ml.training import _load_csv_dataset

        (tmp_path / "m.csv").write_text("file_name,labels\na.wav,wren;jay\nb.wav,\n")
        ds, column = _load_csv_dataset(tmp_path / "m.csv", "category")
        assert column == "labels" and list(ds["labels"]) == [["wren", "jay"], []]

    def test_a_single_label_column_wins_over_labels(self, tmp_path) -> None:
        from bioamla.ml.training import _load_csv_dataset

        (tmp_path / "m.csv").write_text("file_name,category,labels\na.wav,dog,free text\n")
        ds, column = _load_csv_dataset(tmp_path / "m.csv", "category")
        assert column == "category" and list(ds["category"]) == ["dog"]

    def test_labels_are_read_as_text(self, tmp_path) -> None:
        from bioamla.ml.training import _load_csv_dataset

        # pandas would read 1 as 1.0 and NA as missing.
        (tmp_path / "m.csv").write_text("file_name,labels\na.wav,1\nb.wav,\nc.wav,NA\n")
        ds, _ = _load_csv_dataset(tmp_path / "m.csv", "category")
        assert list(ds["labels"]) == [["1"], [], ["NA"]]

    def test_a_labels_column_named_explicitly_is_single_label(self, tmp_path) -> None:
        from bioamla.ml.training import _load_csv_dataset

        (tmp_path / "m.csv").write_text("file_name,labels\na.wav,wren\nb.wav,jay\n")
        ds, column = _load_csv_dataset(tmp_path / "m.csv", "labels")
        assert column == "labels" and list(ds["labels"]) == ["wren", "jay"]


class TestLabelIds:
    """Class names and label ids for a dataset's label column (#380)."""

    def test_classlabel_column_gives_the_feature_names(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import ClassLabel, Dataset, Features, Value

        # Only two of the three classes occur; the ids stay the dataset's.
        features = Features({"audio": Value("string"),
                             "code": ClassLabel(names=["amecro", "bkcchi", "norfli"])})  # fmt: skip
        ds = Dataset.from_dict({"audio": ["a", "b", "c"], "code": [2, 0, 2]}, features=features)

        names, to_id = _label_ids(ds, "code")

        assert names == ["amecro", "bkcchi", "norfli"]
        assert [to_id[v] for v in ds["code"]] == [2, 0, 2]

    def test_string_column_gives_sorted_values(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import Dataset

        ds = Dataset.from_dict({"audio": ["a", "b", "c"], "label": ["frog", "bird", "frog"]})
        names, to_id = _label_ids(ds, "label")
        assert names == ["bird", "frog"]
        assert to_id == {"bird": 0, "frog": 1}

    def test_integer_column_names_are_strings(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import Dataset

        ds = Dataset.from_dict({"audio": ["a", "b", "c"], "target": [18, 7, 18]})
        names, to_id = _label_ids(ds, "target")
        assert names == ["7", "18"]
        assert to_id == {7: 0, 18: 1}

    def test_labels_come_from_every_split(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import Dataset, DatasetDict

        dd = DatasetDict(
            train=Dataset.from_dict({"audio": ["a", "c"], "label": ["frog", "toad"]}),
            test=Dataset.from_dict({"audio": ["b"], "label": ["bird"]}),
        )
        assert _label_ids(dd, "label")[0] == ["bird", "frog", "toad"]

    def test_row_without_a_label_is_an_error(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import Dataset

        ds = Dataset.from_dict({"audio": ["a", "b"], "label": ["frog", None]})
        with pytest.raises(TrainingError, match="1 of 2 rows have no label"):
            _label_ids(ds, "label")

    def test_classlabel_id_outside_its_classes_is_an_error(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import ClassLabel, Dataset, Features, Value

        features = Features({"audio": Value("string"), "code": ClassLabel(names=["a", "b"])})
        ds = Dataset.from_dict({"audio": ["x", "y", "z"], "code": [0, -1, 1]}, features=features)
        with pytest.raises(TrainingError, match="1 of 3 rows have no label"):
            _label_ids(ds, "code")

    def test_a_list_valued_label_column_is_refused(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import Dataset, Features, List, Value

        ds = Dataset.from_dict(
            {"audio": ["a", "b"], "labels": [["dog"], ["cat", "dog"]]},
            features=Features({"audio": Value("string"), "labels": List(Value("string"))}),
        )
        with pytest.raises(TrainingError, match="training needs one label per row"):
            _label_ids(ds, "labels")

    def test_fewer_than_two_classes_are_refused(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import ClassLabel, Dataset, Features, Value

        one = Dataset.from_dict({"audio": ["a", "b"], "category": ["wren", "wren"]})
        with pytest.raises(TrainingError, match="holds only 'wren'.*at least two classes"):
            _label_ids(one, "category")
        # A ClassLabel naming two classes, of which only one occurs.
        cl = Dataset.from_dict(
            {"audio": ["a", "b"], "category": [1, 1]},
            features=Features(
                {"audio": Value("string"), "category": ClassLabel(names=["jay", "wren"])}
            ),
        )
        with pytest.raises(TrainingError, match="holds only 'wren'"):
            _label_ids(cl, "category")
        # The train split decides: a second class only in the test split doesn't count.
        from datasets import DatasetDict

        jay = Dataset.from_dict({"audio": ["c"], "category": ["jay"]})
        with pytest.raises(TrainingError, match="holds only 'wren'"):
            _label_ids(DatasetDict(train=one, test=jay), "category")

    def test_missing_column_is_an_error_naming_the_columns(self) -> None:
        from bioamla.ml.training import _label_ids
        from datasets import Dataset

        ds = Dataset.from_dict({"audio": ["a"], "species": ["frog"]})
        with pytest.raises(TrainingError, match=r"no label column 'category'.*species"):
            _label_ids(ds, "category")


def _write_parquet(path, labels):
    """A Parquet file shaped like a Hub audio dataset's: ``audio`` (bytes, path), ``label``."""
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    audio = [{"bytes": str(i).encode(), "path": f"{i}.wav"} for i in range(len(labels))]
    pd.DataFrame({"audio": audio, "label": labels}).to_parquet(path)
    return path


class TestLoadTrainDatasetRouting:
    def test_existing_file_non_csv_raises(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        f = tmp_path / "data.txt"
        f.write_text("x")
        with pytest.raises(TrainingError, match="neither a CSV or Parquet file nor a directory"):
            _load_train_dataset(str(f), "train", "category")

    def test_hub_with_config(self) -> None:
        from bioamla.ml.training import _load_train_dataset

        with patch("datasets.load_dataset", return_value="DS") as ld:
            out, col = _load_train_dataset("owner/name:HSN", "train", "category")
        assert out == "DS"
        ld.assert_called_once_with("owner/name", "HSN", split="train")

    def test_birdset_without_a_subset_lists_the_subsets(self) -> None:
        from bioamla.ml.training import _load_train_dataset

        with (
            patch("datasets.load_dataset") as ld,
            pytest.raises(TrainingError, match=r"samuelstevens/BirdSet:HSN.*HSN, NBP.*XCM"),
        ):
            _load_train_dataset("owner/BirdSet", "train", "category")
        ld.assert_not_called()

    def test_only_a_repo_named_birdset_needs_a_subset(self) -> None:
        from bioamla.ml.training import _load_train_dataset

        with patch("datasets.load_dataset", return_value="DS") as ld:
            _load_train_dataset("owner/BirdSet-HSN", "train", "category")
        ld.assert_called_once_with("owner/BirdSet-HSN", None, split="train")

        with pytest.raises(TrainingError, match="several subsets"):
            _load_train_dataset("owner/birdset", "train", "category")

    def test_script_based_repo_points_to_a_parquet_copy(self) -> None:
        from bioamla.ml.training import _load_train_dataset

        failure = RuntimeError("Dataset scripts are no longer supported, but found BirdSet.py")
        with (
            patch("datasets.load_dataset", side_effect=failure),
            pytest.raises(TrainingError, match=r"dataset script.*samuelstevens/BirdSet:HSN"),
        ):
            _load_train_dataset("DBD-research-group/BirdSet:HSN", "train", "category")

    def test_plain_hub_id(self) -> None:
        from bioamla.ml.training import _load_train_dataset

        with patch("datasets.load_dataset", return_value="DS") as ld:
            _load_train_dataset("owner/dataset", "train", "category")
        ld.assert_called_once_with("owner/dataset", None, split="train")

    def test_hub_failure_is_a_one_line_training_error(self) -> None:
        from bioamla.ml.training import _load_train_dataset

        failure = RuntimeError("Couldn't reach the Hub:\nconnection refused")
        with (
            patch("datasets.load_dataset", side_effect=failure),
            pytest.raises(TrainingError) as raised,
        ):
            _load_train_dataset("owner/name:HSN", "train", "category")

        message = str(raised.value)
        assert "\n" not in message
        assert "Could not load 'owner/name:HSN' from the Hugging Face Hub" in message
        assert "not a local path either" in message
        assert "Couldn't reach the Hub: connection refused" in message
        assert raised.value.__cause__ is failure

    @pytest.mark.parametrize(
        "missing", ["./data/frogs", "../frogs", "/no/such/frogs", "~/frogs", "a/b/c", "data/"]
    )
    def test_missing_path_is_not_tried_as_a_hub_id(self, missing, tmp_path, monkeypatch) -> None:
        from bioamla.ml.training import _load_train_dataset

        monkeypatch.chdir(tmp_path)
        with (
            patch("datasets.load_dataset") as ld,
            pytest.raises(TrainingError, match="does not exist"),
        ):
            _load_train_dataset(missing, "train", "category")
        ld.assert_not_called()

    def test_home_relative_path_is_expanded(self, tmp_path, monkeypatch) -> None:
        from bioamla.ml.training import _check_dataset_path, _load_train_dataset

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        (tmp_path / "frogs").mkdir()
        (tmp_path / "frogs" / "metadata.csv").write_text("file_name,label\na.wav,x\n")

        _check_dataset_path("~/frogs")
        with patch("bioamla.ml.training._load_csv_dataset", return_value=("DS", "label")) as lc:
            _load_train_dataset("~/frogs", "train", "category")
        assert lc.call_args.args[0] == tmp_path / "frogs" / "metadata.csv"

    def test_missing_windows_drive_path_is_a_path(self) -> None:
        from bioamla.ml.training import _is_local_path

        assert _is_local_path("C:/data/frogs")
        assert _is_local_path("C:\\data\\frogs")

    @pytest.mark.parametrize("hub_id", ["esc50", "owner/name", "owner/name:HSN"])
    def test_hub_ids_are_not_taken_for_paths(self, hub_id) -> None:
        from bioamla.ml.training import _is_local_path

        assert not _is_local_path(hub_id)

    def test_parquet_file_is_loaded(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        file = _write_parquet(tmp_path / "anything.parquet", ["frog", "bird", "frog"])
        ds, col = _load_train_dataset(str(file), "train", "label")

        assert col == "label"
        assert ds["label"] == ["frog", "bird", "frog"]
        assert ds[0]["audio"] == {"bytes": b"0", "path": "0.wav"}

    def test_parquet_folder_loads_the_asked_split(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        _write_parquet(tmp_path / "train-00000-of-00002.parquet", ["frog", "bird"])
        _write_parquet(tmp_path / "train-00001-of-00002.parquet", ["frog"])
        _write_parquet(tmp_path / "test_5s-00000-of-00001.parquet", ["owl"])

        train, _ = _load_train_dataset(str(tmp_path), "train", "label")
        test, _ = _load_train_dataset(str(tmp_path), "test_5s", "label")

        assert train["label"] == ["frog", "bird", "frog"]
        assert test["label"] == ["owl"]

    def test_eval_split_is_loaded_beside_the_training_split(self, tmp_path, caplog) -> None:
        from bioamla.ml.training import _load_train_dataset, _note_unused_splits, _with_eval_split

        _write_parquet(tmp_path / "train-00000-of-00001.parquet", ["frog", "bird"])
        _write_parquet(tmp_path / "test-00000-of-00001.parquet", ["frog"])
        _write_parquet(tmp_path / "test_5s-00000-of-00001.parquet", ["owl"])
        train, _ = _load_train_dataset(str(tmp_path), "train", "label")

        both = _with_eval_split(train, str(tmp_path), "train", "test", "label")
        assert both["train"]["label"] == ["frog", "bird"]
        assert both["test"]["label"] == ["frog"]
        with caplog.at_level("INFO", logger="bioamla.ml.training"):
            _note_unused_splits(str(tmp_path), {"train", "test"})
        assert "not used: test_5s" in caplog.text

    def test_eval_split_needs_named_splits(self, tmp_path) -> None:
        """A source without named splits would evaluate on its training rows."""
        from bioamla.ml.training import _check_eval_split

        single = _write_parquet(tmp_path / "one.parquet", ["frog"])
        csv = tmp_path / "meta.csv"
        csv.write_text("file_name,label\na.wav,frog\n")
        classes = tmp_path / "classes"
        (classes / "frog").mkdir(parents=True)
        for source in (single, csv, classes):
            with pytest.raises(TrainingError, match="no named splits"):
                _check_eval_split(str(source), "train", "test")
        folder = tmp_path / "pq"
        _write_parquet(folder / "train-00000-of-00001.parquet", ["frog"])
        _check_eval_split(str(folder), "train", "test")  # a Parquet folder: fine
        _check_eval_split("owner/ds", "train", "test")  # a Hub id: fine

    def test_eval_split_labels_must_match(self, tmp_path, caplog) -> None:
        import pandas as pd

        from bioamla.ml.training import _load_train_dataset, _with_eval_split

        _write_parquet(tmp_path / "train-00000-of-00001.parquet", ["frog", "bird"])
        _write_parquet(tmp_path / "test-00000-of-00001.parquet", ["frog", "owl"])
        train, _ = _load_train_dataset(str(tmp_path), "train", "label")
        with caplog.at_level("WARNING", logger="bioamla.ml.training"):
            _with_eval_split(train, str(tmp_path), "train", "test", "label")
        assert "never occur in 'train'" in caplog.text and "owl" in caplog.text

        audio = [{"bytes": b"0", "path": "0.wav"}]
        pd.DataFrame({"audio": audio, "label": [3]}).to_parquet(
            tmp_path / "test-00000-of-00001.parquet"
        )
        with pytest.raises(TrainingError, match="differs between the splits"):
            _with_eval_split(train, str(tmp_path), "train", "test", "label")

    def test_eval_split_labels_of_the_same_kind_are_matched(self, tmp_path) -> None:
        """string vs large_string (shards written by different tools) is the same label."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        from bioamla.ml.training import _label_ids, _load_train_dataset, _with_eval_split

        _write_parquet(tmp_path / "train-00000-of-00001.parquet", ["frog", "bird"])
        audio = pa.array([{"bytes": b"0", "path": "0.wav"}])
        table = pa.table({"audio": audio, "label": pa.array(["frog"], type=pa.large_string())})
        pq.write_table(table, tmp_path / "test-00000-of-00001.parquet")
        train, _ = _load_train_dataset(str(tmp_path), "train", "label")
        both = _with_eval_split(train, str(tmp_path), "train", "test", "label")
        assert both["test"]["label"] == ["frog"]
        class_names, label_to_id = _label_ids(both, "label")
        assert label_to_id[both["test"]["label"][0]] == class_names.index("frog")

    def test_label_kinds(self) -> None:
        from bioamla.ml.training import _same_label_kind
        from datasets import ClassLabel, Value

        assert _same_label_kind(Value("string"), Value("large_string"))
        assert _same_label_kind(Value("int64"), Value("int32"))
        assert not _same_label_kind(Value("int64"), Value("string"))
        assert not _same_label_kind(ClassLabel(names=["a"]), Value("int64"))
        assert not _same_label_kind(ClassLabel(names=["a"]), ClassLabel(names=["b"]))
        assert _same_label_kind(ClassLabel(names=["a", "b"]), ClassLabel(names=["a", "b"]))

    def test_eval_split_errors(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset, _with_eval_split
        from datasets import Dataset, DatasetDict

        _write_parquet(tmp_path / "train-00000-of-00001.parquet", ["frog", "bird"])
        train, _ = _load_train_dataset(str(tmp_path), "train", "label")
        with pytest.raises(TrainingError, match="is the training split"):
            _with_eval_split(train, str(tmp_path), "train", "train", "label")
        with pytest.raises(TrainingError, match=r"no Parquet files for the split 'dev'"):
            _with_eval_split(train, str(tmp_path), "train", "dev", "label")
        fixed = DatasetDict(train=Dataset.from_dict({"a": [1]}), test=Dataset.from_dict({"a": [1]}))
        with pytest.raises(TrainingError, match=r"fixed splits \(test, train\)"):
            _with_eval_split(fixed, "meta.csv", "train", "test", "label")

    def test_the_audio_column_is_found_by_its_feature(self, tmp_path, caplog) -> None:
        from bioamla.ml.training import _load_train_dataset, _use_audio_column
        from datasets import Audio, Dataset, DatasetDict, Features, Value

        ds = Dataset.from_dict(
            {"recording": [{"bytes": b"0", "path": "0.wav"}], "species": ["wren"]},
            features=Features({"recording": Audio(decode=False), "species": Value("string")}),
        )
        with caplog.at_level("INFO", logger="bioamla.ml.training"):
            renamed = _use_audio_column(ds, None, "species", "owner/ds")
        assert "audio" in renamed.column_names and "recording" not in renamed.column_names
        assert "using the column 'recording' as the audio" in caplog.text
        both = _use_audio_column(DatasetDict(train=ds, test=ds), None, "species", "owner/ds")
        assert all("audio" in part.column_names for part in both.values())

        ds.to_parquet(tmp_path / "train-00000-of-00001.parquet")  # a Hub export, kept typed
        loaded, _ = _load_train_dataset(str(tmp_path), "train", "species")
        assert "audio" in _use_audio_column(loaded, None, "species", str(tmp_path)).column_names

    def test_each_split_finds_its_own_audio_column(self) -> None:
        from bioamla.ml.training import _use_audio_column
        from datasets import Audio, Dataset, DatasetDict, Features, Value

        def split(column, extra=None):
            data = {column: [{"bytes": b"0", "path": "0.wav"}], "label": ["x"]}
            feats = {column: Audio(decode=False), "label": Value("string")}
            if extra:
                data[extra] = ["name.wav"]
                feats[extra] = Value("string")
            return Dataset.from_dict(data, features=Features(feats))

        both = _use_audio_column(
            DatasetDict(train=split("audio"), test=split("rec", extra="audio")),
            None, "label", "owner/ds",
        )  # fmt: skip
        assert all(isinstance(p.features["audio"], Audio) for p in both.values())
        no_audio = Dataset.from_dict({"clip": ["a"], "label": ["x"]})
        with pytest.raises(TrainingError, match=r"\[test\]: No audio column"):
            _use_audio_column(DatasetDict(train=split("audio"), test=no_audio),
                              None, "label", "owner/ds")  # fmt: skip

    def test_the_audio_column_can_be_named(self, tmp_path) -> None:
        from bioamla.ml.training import _use_audio_column
        from datasets import Audio, Dataset, Features, Value

        ds = Dataset.from_dict({"wav": ["a.wav"], "audio": ["not it"], "label": ["x"]})
        named = _use_audio_column(ds, "wav", "label", "owner/ds")
        assert named["audio"] == ["a.wav"]
        with pytest.raises(TrainingError, match=r"'nope' not found.*--audio-column"):
            _use_audio_column(ds, "nope", "label", "owner/ds")
        with pytest.raises(TrainingError, match="both 'label'"):
            _use_audio_column(ds, "label", "label", "owner/ds")
        local = Dataset.from_dict({"audio": ["a.wav"], "label": ["x"]})  # CSV/folder paths
        assert _use_audio_column(local, None, "label", "owner/ds") is local
        csv = tmp_path / "meta.csv"
        csv.write_text("file_name,label\n")
        with pytest.raises(TrainingError, match="file paths already"):
            _use_audio_column(local, "audio", "label", str(csv))
        bare = Dataset.from_dict({"clip": ["a.wav"], "label": ["x"]})
        with pytest.raises(TrainingError, match=r"No audio column.*'clip'"):
            _use_audio_column(bare, None, "label", "owner/ds")
        # A string column called audio beside the real Audio column: the Audio wins.
        mixed = Dataset.from_dict(
            {"audio": ["name.wav"], "rec": [{"bytes": b"0", "path": "0.wav"}], "label": ["x"]},
            features=Features(
                {"audio": Value("string"), "rec": Audio(decode=False), "label": Value("string")}
            ),
        )
        assert _use_audio_column(mixed, None, "label", "owner/ds")["audio"][0]["path"] == "0.wav"
        with pytest.raises(TrainingError, match="label column is called 'audio'"):
            _use_audio_column(mixed, None, "audio", "owner/ds")

    def test_parquet_path_with_glob_characters(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        folder = tmp_path / "set[1] *"
        _write_parquet(folder / "train-00000-of-00001.parquet", ["frog", "bird"])
        ds, _ = _load_train_dataset(str(folder), "train", "label")
        assert ds["label"] == ["frog", "bird"]

    def test_parquet_shard_names(self, tmp_path) -> None:
        from bioamla.ml.training import _parquet_files

        for name in ("train-00000-of-00001-a1b2c3d4.parquet", "dev-set-00000-of-00002.parquet",
                     "dev-set-00001-of-00002.PARQUET", "test.parquet"):  # fmt: skip
            _write_parquet(tmp_path / name, ["frog"])
        splits = _parquet_files(tmp_path)
        assert {k: len(v) for k, v in splits.items()} == {"train": 1, "dev-set": 2, "test": 1}

    def test_parquet_keeps_the_hub_features(self, tmp_path) -> None:
        from bioamla.ml.training import _label_ids, _load_train_dataset
        from datasets import Audio, ClassLabel, Dataset, Features

        features = Features({"audio": Audio(decode=False), "code": ClassLabel(names=["a", "b"])})
        Dataset.from_dict(
            {"audio": [{"bytes": b"0", "path": "0.wav"}] * 2, "code": [1, 0]}, features=features
        ).to_parquet(tmp_path / "train-00000-of-00001.parquet")

        ds, _ = _load_train_dataset(str(tmp_path), "train", "code")
        assert isinstance(ds.features["audio"], Audio)
        assert _label_ids(ds, "code")[0] == ["a", "b"]

    def test_parquet_folder_in_data_subfolder(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        _write_parquet(tmp_path / "data" / "train.parquet", ["frog"])
        ds, _ = _load_train_dataset(str(tmp_path), "train", "label")
        assert ds["label"] == ["frog"]

    def test_parquet_folder_without_the_split_lists_its_splits(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        _write_parquet(tmp_path / "test-00000-of-00001.parquet", ["owl"])
        _write_parquet(tmp_path / "validation.parquet", ["owl"])
        with pytest.raises(TrainingError, match=r"split 'train'.*\['test', 'validation'\]"):
            _load_train_dataset(str(tmp_path), "train", "label")

    def test_parquet_without_audio_column_is_an_error(self, tmp_path) -> None:
        import pandas as pd

        from bioamla.ml.training import _load_train_dataset

        pd.DataFrame({"file": ["a.wav"], "label": ["frog"]}).to_parquet(tmp_path / "train.parquet")
        with pytest.raises(TrainingError, match=r"no 'audio' column.*file"):
            _load_train_dataset(str(tmp_path), "train", "label")

    def test_unreadable_parquet_is_a_training_error(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        (tmp_path / "train.parquet").write_text("not parquet")
        with pytest.raises(TrainingError, match="Could not read the Parquet files"):
            _load_train_dataset(str(tmp_path), "train", "label")

    def test_missing_parquet_file_is_an_error(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        with (
            patch("datasets.load_dataset") as ld,
            pytest.raises(TrainingError, match="Parquet file .* does not exist"),
        ):
            _load_train_dataset(str(tmp_path / "train.parquet"), "train", "label")
        ld.assert_not_called()

    def test_metadata_csv_wins_over_parquet_files(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        (tmp_path / "metadata.csv").write_text("file_name,label\na.wav,x\n")
        _write_parquet(tmp_path / "train.parquet", ["frog"])
        with patch("bioamla.ml.training._load_csv_dataset", return_value=("DS", "label")) as lc:
            _load_train_dataset(str(tmp_path), "train", "category")
        lc.assert_called_once()

    def test_dir_with_metadata_routes_to_csv(self, tmp_path) -> None:
        from bioamla.ml.training import _load_train_dataset

        (tmp_path / "metadata.csv").write_text("file_name,label\na.wav,x\n")
        with patch("bioamla.ml.training._load_csv_dataset", return_value=("DS", "label")) as lc:
            out, col = _load_train_dataset(str(tmp_path), "train", "category")
        assert out == "DS"
        lc.assert_called_once()


# ---------------------------------------------------------------------------
# Progress / cancel callback
# ---------------------------------------------------------------------------


class TestProgressCallback:
    @staticmethod
    def _state(step: int) -> SimpleNamespace:
        return SimpleNamespace(
            global_step=step, max_steps=10, epoch=step / 5, is_world_process_zero=True
        )

    def test_reports_steps_loss_and_eval(self) -> None:
        from transformers import TrainerControl

        from bioamla.ml.training import _progress_callback

        seen = []
        cb = _progress_callback(seen.append, None)
        control = TrainerControl()

        cb.on_step_end(None, self._state(1), control)
        cb.on_log(None, self._state(1), control, logs={"loss": 0.9})
        cb.on_evaluate(
            None,
            self._state(5),
            control,
            metrics={"eval_accuracy": 0.5, "eval_runtime": 3.2, "epoch": 1},
        )
        cb.on_step_end(None, self._state(6), control)

        assert [p.step for p in seen] == [1, 1, 5, 6]
        assert seen[0].loss is None
        assert seen[1].loss == 0.9  # reported as soon as it is logged
        assert seen[3].loss == 0.9
        assert seen[3].total_steps == 10
        assert seen[3].epoch == 1.2
        assert seen[3].eval_metrics == {"eval_accuracy": 0.5}
        assert seen[3].to_dict()["eval_metrics"] == {"eval_accuracy": 0.5}
        assert control.should_training_stop is False

    def test_should_stop_ends_training(self) -> None:
        from transformers import TrainerControl

        from bioamla.ml.training import _progress_callback

        stop = {"now": False}
        cb = _progress_callback(None, lambda: stop["now"])
        control = TrainerControl()

        cb.on_step_end(None, self._state(1), control)
        assert not cb.cancelled
        stop["now"] = True
        # transformers' flow callback runs first and may schedule eval/save.
        control.should_evaluate = control.should_save = True
        cb.on_step_end(None, self._state(2), control)
        assert cb.cancelled
        assert control.should_training_stop is True
        assert not control.should_evaluate
        assert not control.should_save

        # ...and again at the end of the interrupted epoch.
        epoch_control = TrainerControl(should_evaluate=True, should_save=True)
        cb.on_epoch_end(None, self._state(2), epoch_control)
        assert not epoch_control.should_evaluate
        assert not epoch_control.should_save

    def test_stop_on_last_step_keeps_the_run(self) -> None:
        from transformers import TrainerControl

        from bioamla.ml.training import _progress_callback

        cb = _progress_callback(None, lambda: True)
        control = TrainerControl()
        state = SimpleNamespace(global_step=10, max_steps=10, epoch=2.0, is_world_process_zero=True)
        cb.on_step_end(None, state, control)
        assert not cb.cancelled
        assert control.should_training_stop is False


class TestTrainingHelpers:
    def test_cleanup_step_logs_instead_of_raising(self, caplog) -> None:
        from bioamla.ml.training import _cleanup_step

        def boom() -> None:
            raise RuntimeError("tracking server down")

        with caplog.at_level("WARNING", logger="bioamla"):
            _cleanup_step("end the MLflow run", boom)
        assert "Could not end the MLflow run after training: tracking server down" in caplog.text

    @pytest.mark.parametrize(
        ("report_to", "adds_mlflow", "left"),
        [
            ("tensorboard", False, ["tensorboard"]),
            (["tensorboard", "mlflow"], True, ["tensorboard"]),
            ("none", False, ["none"]),
            ("mlflow", True, ["none"]),
        ],
    )
    def test_mlflow_has_one_writer(self, report_to, adds_mlflow, left) -> None:
        from bioamla.ml.trackers import MLflowTracker
        from bioamla.ml.training import _run_trackers

        trackers, remaining = _run_trackers(None, report_to)
        assert [type(t) for t in trackers._trackers] == ([MLflowTracker] if adds_mlflow else [])
        assert remaining == left  # transformers never gets "mlflow"

    @pytest.mark.parametrize("installed", [["mlflow", "tensorboard"], ["tensorboard"]])
    def test_all_expands_to_installed_integrations(self, installed) -> None:
        from bioamla.ml.training import _run_trackers

        with patch(
            "transformers.integrations.get_available_reporting_integrations",
            return_value=installed,
        ):
            trackers, remaining = _run_trackers(None, "all")
        assert bool(trackers) is ("mlflow" in installed)  # no warning without mlflow
        assert remaining == ["tensorboard"]

    def test_callers_mlflow_tracker_is_the_only_writer(self) -> None:
        from bioamla.ml.trackers import MLflowTracker
        from bioamla.ml.training import _run_trackers

        mine = MLflowTracker(experiment="x")
        trackers, remaining = _run_trackers([mine], ["mlflow", "tensorboard"])
        assert trackers._trackers == [mine]
        assert remaining == ["tensorboard"]

    def test_failing_tracker_only_warns(self, caplog) -> None:
        from bioamla.ml.training import _Trackers

        broken, fine = MagicMock(), MagicMock()
        broken.start_run.side_effect = ConnectionError("server down")
        with caplog.at_level("WARNING", logger="bioamla"):
            _Trackers([broken, fine]).call("start_run", "run", {})
        fine.start_run.assert_called_once_with("run", {})
        assert "Could not call MagicMock.start_run: server down" in caplog.text


# ---------------------------------------------------------------------------
# Full train_ast orchestration (everything heavy mocked)
# ---------------------------------------------------------------------------


def _real_dataset_dict(folder):
    """A tiny DatasetDict of real (silent, synthetic) WAV files, as local datasets hold
    them: paths, decoded by bioamla. Real ``Dataset``/``DatasetDict`` objects keep
    train_ast's ``isinstance`` checks happy, and nothing touches the network."""
    import numpy as np
    import soundfile as sf

    from datasets import Dataset, DatasetDict

    for c in "abcd":
        sf.write(f"{folder}/{c}.wav", np.zeros(16000, dtype=np.float32), 16000)

    def _split():
        return Dataset.from_dict(
            {"audio": [f"{folder}/{c}.wav" for c in "abcd"], "category": ["x", "y", "x", "y"]}
        )

    return DatasetDict({"train": _split(), "test": _split()})


@pytest.mark.slow
class TestTrainAst:
    def test_augmentation_validation_rejected(self) -> None:
        pytest.importorskip("audiomentations")
        from bioamla.datasets.augmentation import WaveformAugmentationConfig
        from bioamla.ml.training import train_ast

        bad = WaveformAugmentationConfig(add_noise=True, noise_min_snr=30.0, noise_max_snr=10.0)
        with pytest.raises(TrainingError):
            train_ast(train_dataset="owner/ds", augmentation=bad)

    @staticmethod
    def _mocks(fake_trainer, folder, trainer_cls=None):
        """The heavy-dependency patches shared by the mocked full-loop tests."""
        from contextlib import ExitStack

        class _FE:
            model_input_names = ["input_values"]
            sampling_rate = 16000
            max_length = 1024
            do_normalize = True
            mean = 0.0
            std = 1.0

            def __call__(self, wavs, sampling_rate=None, return_tensors=None):
                return {"input_values": torch.zeros(len(wavs), 4, 8)}

            def save_pretrained(self, path):
                (Path(path) / "preprocessor_config.json").write_text("{}")

        fake_config = SimpleNamespace(num_labels=2, label2id={}, id2label={})
        stack = ExitStack()
        for target, value in [
            ("bioamla.ml.training._load_train_dataset", (_real_dataset_dict(folder), "category")),
            ("transformers.ASTFeatureExtractor.from_pretrained", _FE()),
            ("transformers.ASTConfig.from_pretrained", fake_config),
            ("transformers.ASTForAudioClassification.from_pretrained", MagicMock()),
            ("transformers.TrainingArguments", MagicMock()),
        ]:
            stack.enter_context(patch(target, return_value=value))
        stack.enter_context(
            patch("transformers.Trainer", trainer_cls or MagicMock(return_value=fake_trainer))
        )
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
        return stack

    def test_cancel_during_training_saves_nothing(self, tmp_path) -> None:
        from transformers import TrainerControl

        from bioamla.exceptions import TrainingCancelled
        from bioamla.ml.training import train_ast

        fake_trainer = MagicMock()
        fake_trainer.accelerator = None
        seen = []
        training = {"started": False}

        def make_trainer(*args, callbacks=None, **kwargs):
            def train():
                training["started"] = True
                state = SimpleNamespace(
                    global_step=1, max_steps=8, epoch=0.25, is_world_process_zero=True
                )
                callbacks[0].on_step_end(None, state, TrainerControl())

            fake_trainer.train.side_effect = train
            return fake_trainer

        with self._mocks(fake_trainer, tmp_path, trainer_cls=MagicMock(side_effect=make_trainer)):
            with pytest.raises(TrainingCancelled):
                train_ast(
                    train_dataset="owner/ds",
                    training_dir=str(tmp_path),
                    dataloader_num_workers=1,
                    on_progress=seen.append,
                    # Stop on the first step, not during preprocessing.
                    should_stop=lambda: training["started"],
                )

        assert [p.step for p in seen] == [1]
        fake_trainer.save_model.assert_not_called()
        assert not (tmp_path / "best_model").exists()

    def test_cancel_before_training_builds_no_trainer(self, tmp_path, caplog) -> None:
        from bioamla.exceptions import TrainingCancelled
        from bioamla.ml.training import train_ast

        trainer_cls = MagicMock()
        with self._mocks(MagicMock(), tmp_path, trainer_cls=trainer_cls):
            with pytest.raises(TrainingCancelled, match="before loading the dataset"):
                train_ast(
                    train_dataset="owner/ds",
                    training_dir=str(tmp_path),
                    dataloader_num_workers=1,
                    should_stop=lambda: True,
                )
        trainer_cls.assert_not_called()
        # No "started" record, so no run is left without a status record.
        assert "Training run" not in caplog.text

    def test_a_missing_decoder_is_reported_not_filtered(self, tmp_path) -> None:
        from bioamla.exceptions import DependencyError
        from bioamla.ml.training import train_ast

        def no_decoder(
            audio, sampling_rate, max_seconds=None, start=0.0
        ):  # not a mock: dill can't hash it
            raise DependencyError("ffmpeg is missing")

        with (
            self._mocks(MagicMock(), tmp_path),
            patch("bioamla.ml.training.decode_example_audio", no_decoder),
            pytest.raises(DependencyError, match="ffmpeg"),
        ):
            train_ast(train_dataset="owner/ds", training_dir=str(tmp_path),
                      dataloader_num_workers=1)  # fmt: skip

    def test_full_loop_mocked(self, tmp_path) -> None:
        from bioamla.ml.training import train_ast

        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(
            log_history=[{"eval_accuracy": 0.75, "eval_loss": 0.3}]
        )
        fake_trainer.accelerator = None

        trainer_cls = MagicMock(return_value=fake_trainer)
        with self._mocks(fake_trainer, tmp_path, trainer_cls=trainer_cls):
            result = train_ast(
                train_dataset="owner/ds",
                training_dir=str(tmp_path),
                num_train_epochs=2,
                # Keep filter/map single-process: avoids forking a multi-threaded
                # test process (Python 3.13 DeprecationWarning) and runs faster.
                dataloader_num_workers=1,
            )

        assert result.epochs == 2
        assert result.final_accuracy == 0.75
        assert result.final_loss == 0.3
        assert result.final_cmap is None  # a single-label run has no cmAP
        fake_trainer.train.assert_called_once()
        fake_trainer.save_model.assert_called_once()
        # The Trainer saves the feature extractor with the model (and checkpoints).
        extractor = trainer_cls.call_args.kwargs["processing_class"]
        assert extractor.do_normalize and extractor.model_input_names == ["input_values"]

    @pytest.mark.parametrize("stretch", [False, True])
    def test_training_decodes_only_the_window(self, tmp_path, stretch) -> None:
        pytest.importorskip("audiomentations")
        import bioamla.ml.training as training
        from bioamla.datasets.augmentation import WaveformAugmentationConfig

        seen = []
        real = training.decode_example_audio

        def recording(audio, sampling_rate, max_seconds=None, start=0.0):
            seen.append(max_seconds)
            return real(audio, sampling_rate, max_seconds, start)

        aug = (
            WaveformAugmentationConfig(time_stretch=True, time_stretch_max=1.5) if stretch else None
        )
        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[{"eval_accuracy": 0.5}])
        fake_trainer.accelerator = None
        trainer_cls = MagicMock(return_value=fake_trainer)
        with (
            self._mocks(fake_trainer, tmp_path, trainer_cls=trainer_cls),
            patch.object(training, "decode_example_audio", recording),
        ):
            training.train_ast(train_dataset="owner/ds", training_dir=str(tmp_path),
                               dataloader_num_workers=1, augmentation=aug)  # fmt: skip
            window = training.model_input_seconds(SimpleNamespace(max_length=1024,
                                                                  sampling_rate=16000))  # fmt: skip
            assert seen and None not in seen  # preprocessing (check, statistics) windowed
            kwargs = trainer_cls.call_args.kwargs
            seen.clear()
            kwargs["train_dataset"][0]  # one training example through its transform
            train_windows = list(seen)
            seen.clear()
            kwargs["eval_dataset"][0]  # one evaluation example through its transform
            eval_windows = list(seen)
        assert train_windows == pytest.approx([window * (1.5 if stretch else 1.0)])
        assert eval_windows == pytest.approx([window])  # evaluation is never stretched

    def test_metrics_are_computed_locally(self, tmp_path, monkeypatch) -> None:
        """No metric is fetched from the Hub: evaluate.load() would need the network."""
        import builtins

        import numpy as np

        from bioamla.ml.training import train_ast

        real_import = builtins.__import__

        def no_evaluate(name, *args, **kwargs):
            if name == "evaluate" or name.startswith("evaluate."):
                raise AssertionError("training imported evaluate")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_evaluate)
        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[{"eval_accuracy": 0.5}])
        fake_trainer.accelerator = None
        trainer_cls = MagicMock(return_value=fake_trainer)
        with self._mocks(fake_trainer, tmp_path, trainer_cls=trainer_cls):
            train_ast(train_dataset="owner/ds", training_dir=str(tmp_path),
                      dataloader_num_workers=1)  # fmt: skip

        compute_metrics = trainer_cls.call_args.kwargs["compute_metrics"]
        logits = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.6, 0.4]])
        pred = SimpleNamespace(predictions=logits, label_ids=np.array([0, 1, 1, 1]))
        metrics = compute_metrics(pred)
        assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
        assert metrics["accuracy"] == 0.5
        assert metrics["precision"] == 1.0  # binary: the one predicted 1 is right
        assert metrics["recall"] == pytest.approx(1 / 3)
        assert all(isinstance(v, float) for v in metrics.values())

    @pytest.mark.parametrize("eval_split", [None, "test"])
    def test_the_result_says_what_was_evaluated(self, tmp_path, eval_split) -> None:
        import bioamla.ml.training as training
        from datasets import Dataset

        whole = _real_dataset_dict(tmp_path)
        loads = []

        def load(train_dataset, split, label_column):
            loads.append(split)
            rows = 10 if split == "train" else 3
            part = Dataset.from_dict(
                {"audio": [whole["train"]["audio"][i % 4] for i in range(rows)],
                 "category": ["x", "y"] * (rows // 2) + ["x"] * (rows % 2)}
            )  # fmt: skip
            return part, "category"

        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[{"eval_accuracy": 0.5}])
        fake_trainer.accelerator = None
        with (
            self._mocks(fake_trainer, tmp_path),
            patch.object(training, "_load_train_dataset", load),
        ):
            result = training.train_ast(train_dataset="owner/ds", training_dir=str(tmp_path),
                                        dataloader_num_workers=1, eval_split=eval_split)  # fmt: skip
        if eval_split is None:
            assert loads == ["train"]
            assert (result.train_rows, result.eval_rows, result.eval_split) == (8, 2, None)
        else:
            assert loads == ["train", "test"]
            assert (result.train_rows, result.eval_rows, result.eval_split) == (10, 3, "test")
        assert result.to_dict()["eval_split"] == eval_split

    def test_a_fixed_validation_split_is_reported_by_name(self, tmp_path) -> None:
        import bioamla.ml.training as training
        from datasets import DatasetDict

        whole = _real_dataset_dict(tmp_path)
        fixed = DatasetDict(train=whole["train"], validation=whole["test"])
        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[{"eval_accuracy": 0.5}])
        fake_trainer.accelerator = None
        with (
            self._mocks(fake_trainer, tmp_path),
            patch.object(training, "_load_train_dataset", return_value=(fixed, "category")),
        ):
            result = training.train_ast(train_dataset="meta.csv", training_dir=str(tmp_path),
                                        dataloader_num_workers=1)  # fmt: skip
        assert (result.eval_split, result.eval_rows) == ("validation", 4)

    @pytest.mark.parametrize("only", ["test", "validation"])
    def test_fixed_splits_without_train_hold_out_from_the_one_split(
        self, tmp_path, only, caplog
    ) -> None:
        import bioamla.ml.training as training
        from datasets import DatasetDict

        whole = _real_dataset_dict(tmp_path)
        fixed = DatasetDict({only: whole["train"]})
        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[{"eval_accuracy": 0.5}])
        fake_trainer.accelerator = None
        with (
            self._mocks(fake_trainer, tmp_path),
            patch.object(training, "_load_train_dataset", return_value=(fixed, "category")),
            caplog.at_level("WARNING", logger="bioamla.ml.training"),
        ):
            result = training.train_ast(train_dataset="pulled", training_dir=str(tmp_path),
                                        dataloader_num_workers=1)  # fmt: skip
        assert f"no train split, only '{only}'" in caplog.text
        assert (result.train_rows, result.eval_rows, result.eval_split) == (3, 1, None)

    def test_several_splits_without_train_are_refused(self, tmp_path) -> None:
        import bioamla.ml.training as training
        from datasets import DatasetDict

        whole = _real_dataset_dict(tmp_path)
        fixed = DatasetDict(test=whole["train"], validation=whole["test"])
        with (
            self._mocks(MagicMock(), tmp_path),
            patch.object(training, "_load_train_dataset", return_value=(fixed, "category")),
            pytest.raises(TrainingError, match=r"splits test, validation and none called train"),
        ):
            training.train_ast(train_dataset="pulled", training_dir=str(tmp_path),
                               dataloader_num_workers=1)  # fmt: skip

    def test_training_reads_windows_around_the_events(self, tmp_path) -> None:
        import bioamla.ml.training as training
        from datasets import Dataset, DatasetDict

        whole = _real_dataset_dict(tmp_path)

        def with_events(part):
            return Dataset.from_dict(
                {**part.to_dict(), "events": [[[20.0, 22.0], [40.0, 42.0]]] * len(part)}
            )

        fixed = DatasetDict(train=with_events(whole["train"]), test=with_events(whole["test"]))
        starts = []
        real = training.decode_example_audio

        def recording(audio, sampling_rate, max_seconds=None, start=0.0):
            starts.append(start)
            return real(audio, sampling_rate, max_seconds, start)

        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[{"eval_accuracy": 0.5}])
        fake_trainer.accelerator = None
        trainer_cls = MagicMock(return_value=fake_trainer)
        with (
            self._mocks(fake_trainer, tmp_path, trainer_cls=trainer_cls),
            patch.object(training, "_load_train_dataset", return_value=(fixed, "category")),
            patch.object(training, "decode_example_audio", recording),
        ):
            training.train_ast(train_dataset="ds", training_dir=str(tmp_path),
                               dataloader_num_workers=1, event_column="events")  # fmt: skip
            window = training.model_input_seconds(SimpleNamespace(max_length=1024,
                                                                  sampling_rate=16000))  # fmt: skip
            heard = window - 1.0  # what the model hears, without the decode margin
            first = 21.0 - heard / 2
            # (The fixture's files are 1 s long, so each window also falls back to the start.)
            asked = {round(x, 6) for x in starts if x}
            assert asked == {round(first, 6)}  # check, statistics
            kwargs = trainer_cls.call_args.kwargs
            starts.clear()
            for _ in range(30):
                kwargs["train_dataset"][0]
            asked = {round(x, 6) for x in starts if x}
            assert asked == {round(first, 6), round(41.0 - heard / 2, 6)}
            starts.clear()
            kwargs["eval_dataset"][0]
            assert starts[0] == pytest.approx(first)
            # The Trainer must leave the event column for the transform to read.
            from transformers import TrainingArguments

            assert TrainingArguments.call_args.kwargs["remove_unused_columns"] is False

    def test_a_list_label_column_trains_a_multi_label_model(self, tmp_path, caplog) -> None:
        import numpy as np

        import bioamla.ml.training as training
        from datasets import Dataset, DatasetDict

        whole = _real_dataset_dict(tmp_path)

        def listed(part, rows):
            return Dataset.from_dict({"audio": part["audio"], "category": rows})

        fixed = DatasetDict(
            train=listed(whole["train"], [["x"], ["y"], ["x", "y"], []]),
            test=listed(whole["test"], [["y"], [], ["x"], ["x", "y"]]),
        )
        fake_trainer = MagicMock()
        # The last evaluation scored 0.55, but the best checkpoint (loaded at the end)
        # scored 0.62: the run reports the saved model's cmAP.
        history = [
            {"eval_accuracy": 0.4, "eval_loss": 0.6, "eval_cmap": 0.62, "step": 10},
            {"eval_accuracy": 0.5, "eval_loss": 0.5, "eval_cmap": 0.55, "step": 20},
        ]
        fake_trainer.state = SimpleNamespace(
            log_history=history, best_model_checkpoint=str(tmp_path / "checkpoint-10")
        )
        fake_trainer.accelerator = None
        trainer_cls = MagicMock(return_value=fake_trainer)
        with (
            self._mocks(fake_trainer, tmp_path, trainer_cls=trainer_cls),
            patch.object(training, "_load_train_dataset", return_value=(fixed, "category")),
            caplog.at_level("INFO", logger="bioamla.ml.training"),
        ):
            result = training.train_ast(train_dataset="ds", training_dir=str(tmp_path),
                                        dataloader_num_workers=1)  # fmt: skip
            from transformers import ASTForAudioClassification

            config = ASTForAudioClassification.from_pretrained.call_args.kwargs["config"]
            kwargs = trainer_cls.call_args.kwargs
            example = kwargs["train_dataset"][3]
            from transformers import TrainingArguments

            best_metric = TrainingArguments.call_args.kwargs["metric_for_best_model"]
        assert "training a multi-label model" in caplog.text
        assert config.problem_type == "multi_label_classification"
        assert [float(v) for v in example["labels"]] == [0.0, 0.0]  # the empty row
        metrics = kwargs["compute_metrics"](
            SimpleNamespace(predictions=np.array([[4.0, -4.0]]), label_ids=np.array([[1.0, 0.0]]))
        )
        assert metrics["accuracy"] == 1.0 and "cmap" in metrics
        assert best_metric == "cmap"
        assert result.final_cmap == 0.62
        assert result.final_accuracy == 0.4 and result.final_loss == 0.6  # the same checkpoint
        import json

        summary = json.loads((tmp_path / "best_model" / "bioamla_run.json").read_text())
        assert summary["result"]["final_cmap"] == 0.62

    def test_multi_label_needs_a_list_column(self, tmp_path) -> None:
        import bioamla.ml.training as training

        with (
            self._mocks(MagicMock(), tmp_path),
            pytest.raises(TrainingError, match="needs a label column holding a list"),
        ):
            training.train_ast(train_dataset="owner/ds", training_dir=str(tmp_path),
                               dataloader_num_workers=1, multi_label=True)  # fmt: skip

    def test_a_file_shorter_than_one_frame_is_filtered_out(self, tmp_path, caplog) -> None:
        import numpy as np
        import soundfile as sf

        import bioamla.ml.training as training
        from datasets import Dataset, DatasetDict

        whole = _real_dataset_dict(tmp_path)
        sf.write(tmp_path / "blip.wav", np.zeros(200, dtype=np.float32), 16000)  # 12.5 ms
        train = Dataset.from_dict(
            {"audio": [*whole["train"]["audio"], str(tmp_path / "blip.wav")],
             "category": [*whole["train"]["category"], "x"]}
        )  # fmt: skip
        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[{"eval_accuracy": 0.5}])
        fake_trainer.accelerator = None
        with (
            self._mocks(fake_trainer, tmp_path),
            patch.object(training, "_load_train_dataset",
                         return_value=(DatasetDict(train=train, test=whole["test"]), "category")),
            caplog.at_level("INFO", logger="bioamla.ml.training"),
        ):  # fmt: skip
            training.train_ast(train_dataset="ds", training_dir=str(tmp_path),
                               dataloader_num_workers=1)  # fmt: skip
        assert "Removed 1 corrupted files from train split" in caplog.text

    def test_training_never_forks_this_torch_live_process(self, tmp_path, monkeypatch) -> None:
        """datasets forks its workers and torch's thread pool deadlocks in a forked child
        (#318, #326): no datasets map or filter takes a ``num_proc``, whatever the
        dataloader setting; the audio check runs on threads. The dataloader workers are
        torch's own forks (its worker loop sets one thread before any op), and stay so:
        spawning costs a torch re-import per worker per epoch."""
        from bioamla.ml.training import train_ast
        from datasets import Dataset

        procs, original_map, original_filter = {}, Dataset.map, Dataset.filter

        def recording_map(self, function, *args, **kwargs):
            procs[getattr(function, "__name__", None)] = kwargs.get("num_proc")
            return original_map(self, function, *args, **kwargs)

        def recording_filter(self, function, *args, **kwargs):
            procs["filter"] = kwargs.get("num_proc")
            return original_filter(self, function, *args, **kwargs)

        monkeypatch.setattr(Dataset, "map", recording_map)
        monkeypatch.setattr(Dataset, "filter", recording_filter)
        # One unreadable file in each split: the threaded check has to drop it.
        dataset = _real_dataset_dict(tmp_path)
        (tmp_path / "bad.wav").write_bytes(b"not a wav")
        for split in dataset:
            dataset[split] = Dataset.from_dict({
                "audio": list(dataset[split]["audio"]) + [str(tmp_path / "bad.wav")],
                "category": list(dataset[split]["category"]) + ["x"],
            })  # fmt: skip
        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[])
        fake_trainer.accelerator = None
        trainer_cls = MagicMock(return_value=fake_trainer)
        training_args = MagicMock()
        with (
            self._mocks(fake_trainer, tmp_path, trainer_cls=trainer_cls),
            patch("bioamla.ml.training._load_train_dataset", return_value=(dataset, "category")),
            patch("transformers.TrainingArguments", training_args),
        ):
            train_ast(train_dataset="owner/ds", training_dir=str(tmp_path),
                      dataloader_num_workers=4)  # fmt: skip
        assert "compute_stats" in procs and "filter" not in procs
        assert all(num_proc is None for num_proc in procs.values()), procs
        assert training_args.call_args.kwargs["dataloader_num_workers"] == 4
        trained_on = trainer_cls.call_args.kwargs
        assert len(trained_on["train_dataset"]) == 4 and len(trained_on["eval_dataset"]) == 4

    def test_tracker_sees_a_finished_run(self, tmp_path) -> None:
        import json

        from bioamla.ml.training import train_ast

        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(
            log_history=[{"eval_accuracy": 0.75, "eval_loss": 0.3}]
        )
        fake_trainer.accelerator = None

        def make_trainer(*args, callbacks=None, **kwargs):
            def train():
                state = SimpleNamespace(
                    global_step=4, max_steps=8, epoch=0.5, is_world_process_zero=True
                )
                callbacks[0].on_log(
                    None, state, None, logs={"loss": 0.5, "epoch": 0.5, "note": "x"}
                )

            fake_trainer.train.side_effect = train
            return fake_trainer

        tracker = MagicMock()
        with self._mocks(fake_trainer, tmp_path, trainer_cls=MagicMock(side_effect=make_trainer)):
            result = train_ast(
                train_dataset="owner/ds",
                training_dir=str(tmp_path),
                dataloader_num_workers=1,
                report_to="none",
                tracker=tracker,
            )

        name, params = tracker.start_run.call_args.args
        assert name == f"bioamla-{result.run_id}"
        assert params["run_id"] == result.run_id and params["labels"]
        tracker.log_metrics.assert_called_once_with(4, {"loss": 0.5, "epoch": 0.5})
        summary = tmp_path / "best_model" / "bioamla_run.json"
        tracker.log_artifact.assert_called_once_with(str(summary))
        assert json.loads(summary.read_text())["result"]["final_accuracy"] == 0.75
        tracker.end_run.assert_called_once_with("finished")

    @pytest.mark.parametrize("outcome", ["cancelled", "failed"])
    def test_tracker_sees_the_real_end_status(self, tmp_path, outcome) -> None:
        from transformers import TrainerControl

        from bioamla.exceptions import TrainingCancelled
        from bioamla.ml.training import train_ast

        fake_trainer = MagicMock()
        fake_trainer.accelerator = None
        training = {"started": False}

        def make_trainer(*args, callbacks=None, **kwargs):
            def train():
                if outcome == "failed":
                    raise RuntimeError("out of memory")
                training["started"] = True
                state = SimpleNamespace(
                    global_step=1, max_steps=8, epoch=0.1, is_world_process_zero=True
                )
                callbacks[0].on_step_end(None, state, TrainerControl())

            fake_trainer.train.side_effect = train
            return fake_trainer

        tracker = MagicMock()
        expected = TrainingCancelled if outcome == "cancelled" else RuntimeError
        with self._mocks(fake_trainer, tmp_path, trainer_cls=MagicMock(side_effect=make_trainer)):
            with pytest.raises(expected):
                train_ast(
                    train_dataset="owner/ds",
                    training_dir=str(tmp_path),
                    dataloader_num_workers=1,
                    report_to="none",
                    tracker=tracker,
                    should_stop=lambda: training["started"],
                )
        tracker.end_run.assert_called_once_with(outcome)
        tracker.log_artifact.assert_not_called()

    def test_failed_summary_write_keeps_the_run_finished(self, tmp_path, caplog) -> None:
        from pathlib import Path

        from bioamla.ml.training import train_ast

        fake_trainer = MagicMock()
        fake_trainer.state = SimpleNamespace(log_history=[])
        fake_trainer.accelerator = None
        tracker = MagicMock()
        real_write = Path.write_text

        def write_text(self, *args, **kwargs):
            if self.name == "bioamla_run.json":
                raise OSError("disk full")
            return real_write(self, *args, **kwargs)

        with self._mocks(fake_trainer, tmp_path), patch.object(Path, "write_text", write_text):
            result = train_ast(
                train_dataset="owner/ds",
                training_dir=str(tmp_path),
                dataloader_num_workers=1,
                report_to="none",
                tracker=tracker,
            )
        assert result.run_id
        assert "disk full" in caplog.text
        tracker.log_artifact.assert_not_called()
        tracker.end_run.assert_called_once_with("finished")


class TestDecodeExampleAudio:
    """Training audio is decoded by bioamla, not by datasets' torchcodec decoder."""

    @pytest.fixture
    def tone(self, tmp_path):
        import numpy as np
        import soundfile as sf

        path = tmp_path / "tone.wav"
        t = np.arange(8000) / 8000
        sf.write(path, np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1) * 0.5, 8000)
        return path

    def test_paths_bytes_and_resampling(self, tone) -> None:
        from bioamla.ml.training import decode_example_audio

        from_path = decode_example_audio(str(tone), 16000)
        assert from_path.dtype.name == "float32" and from_path.ndim == 1
        assert len(from_path) == 16000  # one second, resampled from 8 kHz
        from_dict = decode_example_audio({"path": str(tone), "bytes": None}, 16000)
        from_bytes = decode_example_audio({"path": "tone.wav", "bytes": tone.read_bytes()}, 16000)
        assert len(from_dict) == len(from_bytes) == 16000

    def test_without_a_rate_the_audio_is_not_resampled(self, tone) -> None:
        from bioamla.ml.training import decode_example_audio

        assert len(decode_example_audio(str(tone), None)) == 8000

    def test_missing_audio_is_an_error(self, tmp_path) -> None:
        from bioamla.exceptions import AudioLoadError
        from bioamla.ml.training import decode_example_audio

        with pytest.raises(AudioLoadError):
            decode_example_audio({"path": None, "bytes": None}, 16000)
        with pytest.raises(AudioLoadError):
            decode_example_audio(str(tmp_path / "missing.wav"), 16000)

    def test_a_window_reads_only_the_start(self, tmp_path) -> None:
        import numpy as np
        import soundfile as sf

        from bioamla.ml.training import decode_example_audio

        rng = np.random.default_rng(0)
        wave = (rng.standard_normal(8000 * 30) * 0.1).astype(np.float32)  # 30 s at 8 kHz
        for name, fmt in [("long.wav", "WAV"), ("long.ogg", "OGG")]:
            path = tmp_path / name
            sf.write(path, wave, 8000, format=fmt)
            for audio in (str(path), {"path": name, "bytes": path.read_bytes()}):
                assert len(decode_example_audio(audio, 16000, max_seconds=2.0)) == 32000
                assert len(decode_example_audio(audio, None, max_seconds=2.0)) == 16000
        # A window longer than the file is the whole file.
        assert len(decode_example_audio(str(tmp_path / "long.wav"), None, 60.0)) == len(wave)

    def test_a_missing_file_is_an_error_with_a_window_too(self, tmp_path) -> None:
        from bioamla.exceptions import AudioLoadError
        from bioamla.ml.training import decode_example_audio

        with pytest.raises(AudioLoadError):
            decode_example_audio(str(tmp_path / "missing.wav"), 16000, max_seconds=5.0)

    def test_the_window_gives_the_model_the_same_input_as_the_whole_file(self, tmp_path) -> None:
        import numpy as np
        import soundfile as sf
        from transformers import ASTFeatureExtractor

        from bioamla.ml.training import BatchPreprocessor, model_input_seconds

        fe = ASTFeatureExtractor()  # defaults; nothing downloaded
        rng = np.random.default_rng(1)
        path = tmp_path / "rec.ogg"  # a 40 s recording at 32 kHz, resampled to 16 kHz
        sf.write(path, (rng.standard_normal(32000 * 40) * 0.1).astype(np.float32), 32000)
        batch = {"input_values": [str(path)], "labels": [0]}

        whole = BatchPreprocessor(fe)(batch)["input_values"]
        window = BatchPreprocessor(fe, max_seconds=model_input_seconds(fe))(batch)["input_values"]
        assert whole.shape == window.shape == (1, fe.max_length, fe.num_mel_bins)
        np.testing.assert_allclose(window.numpy(), whole.numpy(), atol=1e-4)
        assert 10.2 < model_input_seconds(fe) < 12

    def test_the_window_covers_the_extractor_without_torchaudio(self) -> None:
        """The numpy fallback frames in samples, so a low rate needs more seconds."""
        from types import SimpleNamespace

        from bioamla.ml.training import model_input_seconds

        low = SimpleNamespace(max_length=1024, sampling_rate=8000)
        assert model_input_seconds(low) > (1023 * 160 + 400) / 8000
        long = SimpleNamespace(max_length=2048, sampling_rate=16000)
        assert model_input_seconds(long) > 2047 * 0.010 + 0.025

    def test_a_window_past_the_end_hears_the_start(self, tmp_path) -> None:
        import numpy as np
        import soundfile as sf

        from bioamla.ml.training import decode_example_audio

        path = tmp_path / "short.wav"
        sf.write(path, np.full(8000 * 3, 0.25, dtype=np.float32), 8000)  # 3 s
        for audio in (str(path), {"path": "short.wav", "bytes": path.read_bytes()}):
            assert len(decode_example_audio(audio, None, 2.0, start=60.0)) == 2 * 8000

    def test_a_window_can_start_part_way_in(self, tmp_path) -> None:
        import numpy as np
        import soundfile as sf

        from bioamla.ml.training import decode_example_audio

        sr = 8000
        wave = np.zeros(sr * 30, dtype=np.float32)
        wave[sr * 20 : sr * 21] = 0.5  # a sound from 20 to 21 s
        for name, fmt in [("rec.wav", "WAV"), ("rec.ogg", "OGG")]:
            path = tmp_path / name
            sf.write(path, wave, sr, format=fmt)
            for audio in (str(path), {"path": name, "bytes": path.read_bytes()}):
                at_start = decode_example_audio(audio, None, 2.0)
                at_event = decode_example_audio(audio, None, 2.0, start=19.5)
                assert len(at_event) == 2 * sr
                assert np.abs(at_start).max() < 0.05 < np.abs(at_event).max()

    def test_training_never_loads_torchcodec(self, tmp_path) -> None:
        """A run over local files never imports torchcodec (it fails with FFmpeg 9)."""
        import subprocess
        import sys

        code = (
            "import sys, builtins\n"
            "real = builtins.__import__\n"
            "def guard(name, *a, **k):\n"
            "    if name.split('.')[0] == 'torchcodec':\n"
            "        raise ImportError('torchcodec imported')\n"
            "    return real(name, *a, **k)\n"
            "builtins.__import__ = guard\n"
            "import pandas as pd\n"
            "from bioamla.ml.training import _dataframe_to_ast_dataset, decode_example_audio\n"
            f"ds, _ = _dataframe_to_ast_dataset(pd.DataFrame({{'audio': [{str(self._wav(tmp_path))!r}], "
            "'label': ['a']}), 'label')\n"
            "print(len(decode_example_audio(ds[0]['audio'], 16000)))\n"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "16000"

    @staticmethod
    def _wav(folder):
        import numpy as np
        import soundfile as sf

        path = folder / "a.wav"
        sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
        return path


class _LengthFeatures:
    """A picklable stand-in feature extractor: each wave's length."""

    sampling_rate = 16000
    model_input_names = ["input_values"]

    def __call__(self, wavs, sampling_rate=None, return_tensors=None):
        return {"input_values": [len(w) for w in wavs]}


def test_the_batch_preprocessor_pickles_for_dataloader_workers(tmp_path) -> None:
    """Spawned DataLoader workers (macOS, Windows) pickle the dataset's transform."""
    import pickle

    import numpy as np
    import soundfile as sf

    from bioamla.ml.training import BatchPreprocessor

    sf.write(tmp_path / "a.wav", np.zeros(8000, dtype=np.float32), 8000)
    pre = pickle.loads(pickle.dumps(BatchPreprocessor(_LengthFeatures())))
    out = pre({"input_values": [str(tmp_path / "a.wav")], "labels": [1]})
    assert out == {"input_values": [16000], "labels": [1]}
