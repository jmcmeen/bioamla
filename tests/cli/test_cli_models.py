"""CLI tests for `bioamla models ast` commands."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from click.testing import CliRunner

from bioamla.cli.cli import cli
from bioamla.exceptions import ModelError, TrainingError
from bioamla.ml.ast_service import TrainResult


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _pred(label="frog", conf=0.9, start=0.0, end=3.0):
    from bioamla.ml.inference import ASTPredictionResult

    return ASTPredictionResult(
        filepath="x.wav",
        start_time=start,
        end_time=end,
        predicted_label=label,
        confidence=conf,
    )


def test_models_group_help(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["models", "--help"])
    assert result.exit_code == 0
    assert "ast" in result.output


def test_ast_group_help(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["models", "ast", "--help"])
    assert result.exit_code == 0
    for sub in ["predict", "train", "evaluate", "embed", "info"]:
        assert sub in result.output


# --- predict -------------------------------------------------------------


def test_ast_predict_whole_file(runner: CliRunner, test_audio_path) -> None:
    inst = MagicMock()
    inst.predict.return_value = _pred()
    with patch("bioamla.ml.inference.ASTInference", return_value=inst):
        result = runner.invoke(cli, ["models", "ast", "predict", test_audio_path])
    assert result.exit_code == 0, result.output
    assert "frog" in result.output


def test_ast_predict_segments(runner: CliRunner, test_audio_path) -> None:
    inst = MagicMock()
    inst.predict_segments.return_value = [_pred(start=0, end=3), _pred(start=3, end=6)]
    with patch("bioamla.ml.inference.ASTInference", return_value=inst):
        result = runner.invoke(
            cli, ["models", "ast", "predict", test_audio_path, "--segment-seconds", "3"]
        )
    assert result.exit_code == 0, result.output
    assert "0.00-3.00s" in result.output


def test_ast_predict_output_csv(runner: CliRunner, test_audio_path, tmp_path) -> None:
    out = tmp_path / "preds.csv"
    inst = MagicMock()
    inst.predict.return_value = _pred()
    with patch("bioamla.ml.inference.ASTInference", return_value=inst):
        result = runner.invoke(cli, ["models", "ast", "predict", test_audio_path, "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "prediction" in out.read_text()


def test_ast_predict_min_confidence(runner: CliRunner, test_audio_path) -> None:
    inst = MagicMock()
    inst.predict.return_value = _pred(conf=0.1)
    with patch("bioamla.ml.inference.ASTInference", return_value=inst):
        result = runner.invoke(
            cli, ["models", "ast", "predict", test_audio_path, "--min-confidence", "0.5"]
        )
    assert result.exit_code == 0
    assert "frog" not in result.output


def test_ast_predict_threshold(runner: CliRunner, test_audio_path) -> None:
    inst = MagicMock()
    inst.predict.return_value = _pred()
    with patch("bioamla.ml.inference.ASTInference", return_value=inst) as cls:
        result = runner.invoke(
            cli, ["models", "ast", "predict", test_audio_path, "--threshold", "0.3"]
        )
    assert result.exit_code == 0, result.output
    assert cls.call_args.kwargs["threshold"] == 0.3
    bad = runner.invoke(cli, ["models", "ast", "predict", test_audio_path, "--threshold", "2"])
    assert bad.exit_code != 0


def test_ast_predict_error(runner: CliRunner, test_audio_path) -> None:
    with patch("bioamla.ml.inference.ASTInference", side_effect=ModelError("load failed")):
        result = runner.invoke(cli, ["models", "ast", "predict", test_audio_path])
    assert result.exit_code != 0


def test_ast_predict_missing_file(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["models", "ast", "predict", "/no/such/file.wav"])
    assert result.exit_code != 0


# --- init-config ---------------------------------------------------------


def test_ast_init_config_creates_file(runner: CliRunner, tmp_path) -> None:
    out = tmp_path / "ast_training.toml"
    result = runner.invoke(cli, ["models", "ast", "init-config", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "Created training config" in result.output
    assert "[augmentation]" in out.read_text()


def test_ast_init_config_exists_without_force(runner: CliRunner, tmp_path) -> None:
    out = tmp_path / "ast_training.toml"
    out.write_text("keep me")
    result = runner.invoke(cli, ["models", "ast", "init-config", "-o", str(out)])
    assert result.exit_code == 1
    assert "--force" in result.output
    assert out.read_text() == "keep me"  # not overwritten


def test_ast_init_config_force_overwrites(runner: CliRunner, tmp_path) -> None:
    out = tmp_path / "ast_training.toml"
    out.write_text("old")
    result = runner.invoke(cli, ["models", "ast", "init-config", "-o", str(out), "--force"])
    assert result.exit_code == 0, result.output
    assert "[training]" in out.read_text()


# --- train ---------------------------------------------------------------


def test_ast_train(runner: CliRunner, tmp_path) -> None:
    result_obj = TrainResult(
        model_path=str(tmp_path / "model"), epochs=1, final_accuracy=0.92, final_loss=0.3,
        train_rows=160, eval_rows=40,
    )  # fmt: skip
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "train", "--train-dataset", "me/ds", "--training-dir", str(tmp_path)],
        )
    assert result.exit_code == 0, result.output
    assert "Training complete" in result.output
    assert "40 rows (held out 20% of training)" in result.output
    assert "cmAP" not in result.output  # only a multi-label run reports it
    m.assert_called_once()
    # Augmentation is off by default — no layers requested means no pipeline.
    assert m.call_args.kwargs["augmentation"] is None


def test_ast_train_reports_a_multi_label_runs_cmap(runner: CliRunner, tmp_path) -> None:
    result_obj = TrainResult(model_path="m", epochs=1, final_cmap=0.6123)
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj),
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "train", "--train-dataset", "me/ds", "--training-dir", str(tmp_path)],
        )
    assert result.exit_code == 0, result.output
    assert "Final eval cmAP" in result.output and "0.6123" in result.output


def test_ast_train_layer_opt_in(runner: CliRunner, tmp_path) -> None:
    result_obj = TrainResult(model_path="m", epochs=1)
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "train", "--train-dataset", "me/ds", "--pitch-shift"],
        )
    assert result.exit_code == 0, result.output
    aug = m.call_args.kwargs["augmentation"]
    # Only the requested layer is enabled; the rest stay off.
    assert aug is not None
    assert aug.pitch_shift is True
    assert aug.add_noise is False
    assert aug.gain is False
    assert aug.clipping_distortion is False


def test_ast_train_per_layer_probability(runner: CliRunner, tmp_path) -> None:
    result_obj = TrainResult(model_path="m", epochs=1)
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            [
                "models",
                "ast",
                "train",
                "--train-dataset",
                "me/ds",
                "--add-noise",
                "--noise-probability",
                "0.3",
            ],
        )
    assert result.exit_code == 0, result.output
    aug = m.call_args.kwargs["augmentation"]
    # The per-layer probability flows onto the config (default would be 0.5).
    assert aug.noise_probability == 0.3


def test_ast_train_multiplier_without_layers_warns(runner: CliRunner, tmp_path, caplog) -> None:
    result_obj = TrainResult(model_path="m", epochs=1)
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "train", "--train-dataset", "me/ds", "--augment-multiplier", "3"],
        )
    assert result.exit_code == 0, result.output
    assert "ignored" in caplog.text  # multiplier is a no-op with no augmentation
    # And it is reset so the training run doesn't duplicate identical rows.
    assert m.call_args.kwargs["augment_multiplier"] == 1
    assert m.call_args.kwargs["augmentation"] is None


def test_ast_train_augmentation_from_toml(runner: CliRunner, tmp_path) -> None:
    cfg = tmp_path / "bioamla.toml"
    cfg.write_text(
        "[augmentation]\nadd_noise = true\nmin_snr_db = 5.0\nmax_snr_db = 25.0\nmultiplier = 3\n"
    )
    result_obj = TrainResult(model_path="m", epochs=1)
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "train", "--train-dataset", "me/ds", "--config", str(cfg)],
        )
    assert result.exit_code == 0, result.output
    aug = m.call_args.kwargs["augmentation"]
    # TOML opts the layer in and sets its range; multiplier flows through too.
    assert aug is not None
    assert aug.add_noise is True
    assert aug.noise_min_snr == 5.0
    assert aug.noise_max_snr == 25.0
    assert m.call_args.kwargs["augment_multiplier"] == 3


def test_ast_train_flag_overrides_toml(runner: CliRunner, tmp_path) -> None:
    cfg = tmp_path / "bioamla.toml"
    cfg.write_text("[augmentation]\nadd_noise = true\n")
    result_obj = TrainResult(model_path="m", epochs=1)
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            [
                "models",
                "ast",
                "train",
                "--train-dataset",
                "me/ds",
                "--config",
                str(cfg),
                "--no-add-noise",
            ],
        )
    assert result.exit_code == 0, result.output
    # Explicit --no-add-noise on the CLI wins over the TOML's add_noise = true,
    # and with no other layer enabled the pipeline is skipped entirely.
    assert m.call_args.kwargs["augmentation"] is None


def test_ast_train_with_config(runner: CliRunner, tmp_path) -> None:
    cfg = tmp_path / "bioamla.toml"
    cfg.write_text(
        "[training]\nepochs = 7\nlearning_rate = 0.001\n[models]\ndefault_ast_model = 'foo/bar'\n"
    )
    result_obj = TrainResult(model_path="m", epochs=1)
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "train", "--train-dataset", "me/ds", "--config", str(cfg)],
        )
    assert result.exit_code == 0, result.output
    # config values overlay defaults
    assert m.call_args.kwargs["num_train_epochs"] == 7
    assert m.call_args.kwargs["base_model"] == "foo/bar"


def test_ast_train_metrics_file(runner: CliRunner, tmp_path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    result_obj = TrainResult(model_path="m", epochs=1)
    args = ["models", "ast", "train", "--train-dataset", "me/ds", "--metrics-file", str(metrics)]
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert m.call_args.kwargs["tracker"].path == metrics
        metrics.write_text("")
        m.reset_mock()
        result = runner.invoke(cli, args)
    assert result.exit_code == 1
    assert "already exists" in result.output
    m.assert_not_called()


def test_ast_train_dry_run(runner: CliRunner, tmp_path) -> None:
    import json

    cfg = tmp_path / "train.toml"
    cfg.write_text("[training]\nepochs = 7\n")
    args = ["models", "ast", "train", "--train-dataset", "me/ds", "--config", str(cfg), "--dry-run"]
    with (
        patch("bioamla.ml.training.train_ast") as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output
        assert "num_train_epochs: 7" in result.output
        uri = ["--mlflow-tracking-uri", "https://me:s3cret@mlflow.example:5000/x"]
        result = runner.invoke(cli, [*args, *uri])
        assert result.exit_code == 0, result.output
        assert "s3cret" not in result.output and "me:***@mlflow.example:5000" in result.output
        result = runner.invoke(cli, ["--json", *args])
    m.assert_not_called()
    assert result.exit_code == 0, result.output
    envelope = json.loads(result.output)
    assert envelope["result"]["dry_run"] is True
    assert envelope["result"]["options"]["num_train_epochs"] == 7


def test_ast_train_error(runner: CliRunner) -> None:
    with (
        patch("bioamla.ml.training.train_ast", side_effect=TrainingError("empty dataset")),
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(cli, ["models", "ast", "train", "--train-dataset", "me/ds"])
    assert result.exit_code != 0


# --- evaluate ------------------------------------------------------------


def test_ast_evaluate(runner: CliRunner, test_audio_dir, tmp_path) -> None:
    pytest.importorskip("torch")
    from bioamla.ml.ast_service import EvaluationResult

    gt = tmp_path / "gt.csv"
    gt.write_text("file_name,label\na.wav,frog\n")
    eval_result = EvaluationResult(
        accuracy=0.9, precision=0.88, recall=0.91, f1_score=0.89, total_samples=10
    )
    with patch("bioamla.ml.ast_service.evaluate_directory", return_value=eval_result):
        result = runner.invoke(cli, ["models", "ast", "evaluate", test_audio_dir, "-g", str(gt)])
    assert result.exit_code == 0, result.output
    assert "Accuracy: 0.9000" in result.output


def test_ast_evaluate_output_json(runner: CliRunner, test_audio_dir, tmp_path) -> None:
    pytest.importorskip("torch")
    from bioamla.ml.ast_service import EvaluationResult

    gt = tmp_path / "gt.csv"
    gt.write_text("file_name,label\na.wav,frog\n")
    out = tmp_path / "res.json"
    eval_result = EvaluationResult(
        accuracy=0.9, precision=0.8, recall=0.8, f1_score=0.8, total_samples=5
    )
    with patch("bioamla.ml.ast_service.evaluate_directory", return_value=eval_result):
        result = runner.invoke(
            cli,
            [
                "models",
                "ast",
                "evaluate",
                test_audio_dir,
                "-g",
                str(gt),
                "-o",
                str(out),
                "--format",
                "json",
            ],
        )
    assert result.exit_code == 0
    assert out.exists()
    assert "accuracy" in out.read_text()


def test_ast_evaluate_error(runner: CliRunner, test_audio_dir, tmp_path) -> None:
    gt = tmp_path / "gt.csv"
    gt.write_text("file_name,label\na.wav,frog\n")
    with patch("bioamla.ml.ast_service.evaluate_directory", side_effect=ModelError("bad model")):
        result = runner.invoke(cli, ["models", "ast", "evaluate", test_audio_dir, "-g", str(gt)])
    assert result.exit_code != 0


# --- embed ---------------------------------------------------------------


def test_ast_embed(runner: CliRunner, test_audio_path, tmp_path) -> None:
    out = tmp_path / "emb.npy"
    with patch(
        "bioamla.ml.ast_service.extract_embeddings_file",
        return_value={"embeddings": np.zeros((1, 768), dtype=np.float32)},
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "embed", test_audio_path, "--model-path", "m", "-o", str(out)],
        )
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_ast_embed_error(runner: CliRunner, test_audio_path, tmp_path) -> None:
    out = tmp_path / "emb.npy"
    with patch("bioamla.ml.ast_service.extract_embeddings_file", side_effect=ModelError("x")):
        result = runner.invoke(
            cli,
            ["models", "ast", "embed", test_audio_path, "--model-path", "m", "-o", str(out)],
        )
    assert result.exit_code != 0


# --- info ----------------------------------------------------------------


def test_ast_info(runner: CliRunner) -> None:
    info = {
        "path": "me/model",
        "model_type": "ast",
        "num_classes": 3,
        "classes": ["a", "b", "c"],
        "has_more_classes": False,
    }
    with patch("bioamla.ml.ast_service.get_model_info", return_value=info):
        result = runner.invoke(cli, ["models", "ast", "info", "me/model"])
    assert result.exit_code == 0, result.output
    assert "me/model" in result.output
    assert "Classes: 3" in result.output


def test_ast_info_more_classes(runner: CliRunner) -> None:
    info = {
        "path": "me/model",
        "model_type": "ast",
        "num_classes": 15,
        "classes": [str(i) for i in range(10)],
        "has_more_classes": True,
    }
    with patch("bioamla.ml.ast_service.get_model_info", return_value=info):
        result = runner.invoke(cli, ["models", "ast", "info", "me/model"])
    assert result.exit_code == 0
    assert "more" in result.output


def test_ast_info_error(runner: CliRunner) -> None:
    with patch("bioamla.ml.ast_service.get_model_info", side_effect=ModelError("not found")):
        result = runner.invoke(cli, ["models", "ast", "info", "me/model"])
    assert result.exit_code != 0


# --- train --config validation ---------------------------------------------


def test_ast_train_rejects_bad_config_before_training(runner: CliRunner, tmp_path) -> None:
    cfg = tmp_path / "bioamla.toml"
    cfg.write_text('[training]\nepochs = "two"\nlerning_rate = 1e-4\n[augmentaton]\n')
    with (
        patch("bioamla.ml.training.train_ast") as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "train", "--train-dataset", "me/ds", "--config", str(cfg)],
        )
    assert result.exit_code == 1
    assert "training.epochs:" in result.output
    assert "training.lerning_rate: unknown field" in result.output
    assert "augmentaton: unknown field" in result.output
    m.assert_not_called()


def test_train_config_template_matches_schema_and_flag_map() -> None:
    pytest.importorskip("torch")
    from dataclasses import asdict

    from bioamla.common.config import tomllib, validate_config
    from bioamla.ml.train_config import (
        TRAIN_CONFIG_KEYS,
        TRAIN_CONFIG_TEMPLATE,
        AstTrainConfigFile,
    )

    # The starter file validates, and sets every key the schema defines.
    template = tomllib.loads(TRAIN_CONFIG_TEMPLATE)
    validate_config(AstTrainConfigFile, template)
    schema_keys = {
        (section, key) for section, table in asdict(AstTrainConfigFile()).items() for key in table
    }
    template_keys = {(s, k) for s, table in template.items() for k in table}
    assert template_keys == schema_keys
    # Every schema key overlays exactly one training option.
    assert set(TRAIN_CONFIG_KEYS.values()) == schema_keys


def test_train_config_accepts_transformers_strategies() -> None:
    pytest.importorskip("torch")
    from transformers.trainer_utils import IntervalStrategy, SaveStrategy

    from bioamla.common.config import validate_config
    from bioamla.ml.train_config import AstTrainConfigFile

    for save in SaveStrategy:
        validate_config(AstTrainConfigFile, {"training": {"save_strategy": save.value}})
    for interval in IntervalStrategy:
        validate_config(AstTrainConfigFile, {"training": {"eval_strategy": interval.value}})


def test_ast_predict_top_k_lists_ranked_labels(runner: CliRunner, test_audio_path) -> None:
    pred = _pred()
    pred.top_k_labels, pred.top_k_scores = ["frog", "toad"], [0.9, 0.06]
    inst = MagicMock()
    inst.predict.return_value = pred
    with patch("bioamla.ml.inference.ASTInference", return_value=inst):
        result = runner.invoke(cli, ["models", "ast", "predict", test_audio_path, "--top-k", "2"])
    assert result.exit_code == 0, result.output
    assert inst.predict.call_args.kwargs["top_k"] == 2
    assert "[frog 0.9000, toad 0.0600]  margin 0.8400" in result.output
    bad = runner.invoke(cli, ["models", "ast", "predict", test_audio_path, "--top-k", "-1"])
    assert bad.exit_code == 2


def test_ast_train_has_no_id_column_option(runner: CliRunner) -> None:
    args = ["models", "ast", "train", "--train-dataset", "x", "--id-column", "target"]
    result = runner.invoke(cli, args)
    assert result.exit_code == 2 and "No such option '--id-column'" in result.output


def test_ast_train_eval_split(runner: CliRunner, tmp_path) -> None:
    result_obj = TrainResult(model_path="m", epochs=1, eval_rows=12, eval_split="validation")
    with (
        patch("bioamla.ml.training.train_ast", return_value=result_obj) as m,
        patch("bioamla.cli.logging_setup.configure_cli_logging"),
    ):
        result = runner.invoke(
            cli,
            ["models", "ast", "train", "--train-dataset", "me/ds", "--eval-split", "validation"],
        )
    assert result.exit_code == 0, result.output
    assert m.call_args.kwargs["eval_split"] == "validation"
    assert "12 rows (split validation)" in result.output
