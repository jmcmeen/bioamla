"""Coverage tests for bioamla.viz.batch."""

import matplotlib

matplotlib.use("Agg")

from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from bioamla.exceptions import NotFoundError  # noqa: E402
from bioamla.viz.batch import batch_generate_spectrograms  # noqa: E402


class TestBatchGenerateSpectrograms:
    def test_generates_all(self, test_audio_dir: str, tmp_path) -> None:
        stats = batch_generate_spectrograms(test_audio_dir, str(tmp_path / "out"), verbose=True)
        assert stats["files_processed"] == 3
        assert stats["files_failed"] == 0

    def test_parallel_matches_sequential(self, test_audio_dir: str, tmp_path) -> None:
        seq = tmp_path / "seq"
        par = tmp_path / "par"
        batch_generate_spectrograms(test_audio_dir, str(seq), verbose=False)
        stats = batch_generate_spectrograms(test_audio_dir, str(par), verbose=False, max_workers=3)
        assert stats["files_processed"] == 3 and stats["files_failed"] == 0
        assert stats["output_dir"] == str(par) and stats["errors"] == []
        assert len(stats["output_files"]) == 3
        for image in seq.glob("*.png"):
            # Same pixels whichever thread drew it: no pyplot state is shared.
            assert (par / image.name).read_bytes() == image.read_bytes()

    def test_jpg_format(self, test_audio_dir: str, tmp_path) -> None:
        stats = batch_generate_spectrograms(
            test_audio_dir,
            str(tmp_path / "out"),
            format="jpg",
            verbose=False,
        )
        assert stats["files_processed"] == 3

    def test_progress_callback(self, test_audio_dir: str, tmp_path) -> None:
        calls = []
        batch_generate_spectrograms(
            test_audio_dir,
            str(tmp_path / "out"),
            verbose=False,
            on_progress=lambda c, t: calls.append((c, t)),
        )
        assert len(calls) == 3
        assert calls[-1] == (3, 3)

    def test_missing_input_raises(self, tmp_path) -> None:
        with pytest.raises(NotFoundError):
            batch_generate_spectrograms(str(tmp_path / "nope"), str(tmp_path / "out"))

    def test_empty_dir(self, tmp_path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        stats = batch_generate_spectrograms(str(empty), str(tmp_path / "out"), verbose=True)
        assert stats["files_processed"] == 0

    def test_per_file_failure_counted(self, test_audio_dir: str, tmp_path) -> None:
        with patch(
            "bioamla.viz.batch.generate_spectrogram",
            side_effect=RuntimeError("render fail"),
        ):
            stats = batch_generate_spectrograms(test_audio_dir, str(tmp_path / "out"), verbose=True)
        assert stats["files_failed"] == 3
        assert stats["files_processed"] == 0


class TestBatchBackend:
    def test_backend_reaches_each_picture(self, test_audio_dir: str, tmp_path) -> None:
        with patch("bioamla.viz.batch.generate_spectrogram") as gen:
            batch_generate_spectrograms(
                test_audio_dir, str(tmp_path), backend="librosa", verbose=False
            )
        assert gen.call_args_list and all(
            c.kwargs["backend"] == "librosa" for c in gen.call_args_list
        )

    def test_an_unknown_backend_is_refused_before_any_file(self, tmp_path) -> None:
        from bioamla.exceptions import InvalidInputError

        with pytest.raises(InvalidInputError, match="auto, librosa, torch"):
            batch_generate_spectrograms(str(tmp_path / "missing"), str(tmp_path), backend="gpu")

    def test_librosa_never_imports_torch(self, test_audio_dir: str, tmp_path) -> None:
        pytest.importorskip("torch")  # without torch this can't fail
        import subprocess
        import sys

        code = (
            "import sys\n"
            "from bioamla.viz.batch import batch_generate_spectrograms\n"
            f"batch_generate_spectrograms({test_audio_dir!r}, {str(tmp_path)!r}, "
            "backend='librosa', verbose=False)\n"
            "print('torch' in sys.modules)\n"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True)  # fmt: skip
        assert out.stdout.strip().splitlines()[-1] == "False"
