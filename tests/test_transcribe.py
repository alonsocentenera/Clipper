"""Offline tests for src/transcribe.py."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# Block the GPU dependency absent in the test environment. Must happen before
# src.transcribe is first imported.
sys.modules.setdefault("faster_whisper", MagicMock())

import src.transcribe as _transcribe  # noqa: E402


class _FakeOs:
    def __init__(
        self,
        name: str = "nt",
        pathsep: str = ";",
        path: str = r"C:\Windows\system32",
        with_add_dll_directory: bool = True,
    ) -> None:
        self.name = name
        self.pathsep = pathsep
        self.environ = {"PATH": path}
        self.dll_directories: list[str] = []
        if with_add_dll_directory:
            self.add_dll_directory = self.dll_directories.append


def _make_cuda_bins(root: Path, packages: tuple[str, ...] = ("cublas", "cudnn")) -> list[Path]:
    bins = [root / "nvidia" / package / "bin" for package in packages]
    for bin_dir in bins:
        bin_dir.mkdir(parents=True)
    return bins


def _patch_environment(monkeypatch: pytest.MonkeyPatch, fake_os: _FakeOs, tmp_path: Path, site_dir: Path) -> None:
    monkeypatch.setattr(_transcribe, "os", fake_os)
    monkeypatch.setattr(
        _transcribe,
        "site",
        SimpleNamespace(
            getsitepackages=lambda: [str(site_dir)],
            getusersitepackages=lambda: str(tmp_path / "user-site"),
        ),
    )
    monkeypatch.setattr(_transcribe, "sys", SimpleNamespace(prefix=str(tmp_path / "prefix")))


def test_register_windows_cuda_dlls_registers_existing_bins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    cublas_bin, cudnn_bin = _make_cuda_bins(site_dir)
    fake_os = _FakeOs(path=r"C:\Windows\system32")
    _patch_environment(monkeypatch, fake_os, tmp_path, site_dir)

    _transcribe._register_windows_cuda_dlls()

    assert fake_os.dll_directories == [str(cublas_bin), str(cudnn_bin)]
    # Each directory is prepended in turn, so the last one found ends up first.
    assert set(fake_os.environ["PATH"].split(";")) == {
        str(cublas_bin),
        str(cudnn_bin),
        r"C:\Windows\system32",
    }


def test_register_windows_cuda_dlls_does_not_duplicate_path_entries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    site_dir = tmp_path / "site-packages"
    cublas_bin, cudnn_bin = _make_cuda_bins(site_dir)
    fake_os = _FakeOs()
    _patch_environment(monkeypatch, fake_os, tmp_path, site_dir)

    _transcribe._register_windows_cuda_dlls()
    _transcribe._register_windows_cuda_dlls()

    entries = fake_os.environ["PATH"].split(";")
    assert entries.count(str(cublas_bin)) == 1
    assert entries.count(str(cudnn_bin)) == 1


def test_register_windows_cuda_dlls_scans_prefix_and_user_site(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()
    (prefix_cublas,) = _make_cuda_bins(tmp_path / "prefix", ("cublas",))
    (user_cudnn,) = _make_cuda_bins(tmp_path / "user-site", ("cudnn",))
    fake_os = _FakeOs()
    _patch_environment(monkeypatch, fake_os, tmp_path, site_dir)

    _transcribe._register_windows_cuda_dlls()

    assert fake_os.dll_directories == [str(prefix_cublas), str(user_cudnn)]


def test_register_windows_cuda_dlls_is_noop_off_windows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    site_dir = tmp_path / "site-packages"
    _make_cuda_bins(site_dir)
    fake_os = _FakeOs(name="posix", pathsep=":", path="/usr/bin")
    _patch_environment(monkeypatch, fake_os, tmp_path, site_dir)

    _transcribe._register_windows_cuda_dlls()

    assert fake_os.dll_directories == []
    assert fake_os.environ["PATH"] == "/usr/bin"


def test_register_windows_cuda_dlls_is_noop_without_add_dll_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    site_dir = tmp_path / "site-packages"
    _make_cuda_bins(site_dir)
    fake_os = _FakeOs(path=r"C:\Windows\system32", with_add_dll_directory=False)
    _patch_environment(monkeypatch, fake_os, tmp_path, site_dir)

    _transcribe._register_windows_cuda_dlls()

    assert fake_os.environ["PATH"] == r"C:\Windows\system32"


def test_transcribe_audio_uses_cache_when_non_empty(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    transcript_path = tmp_path / "transcript.json"
    words_path = tmp_path / "words.json"
    transcript_path.write_text("[]", encoding="utf-8")
    words_path.write_text("[]", encoding="utf-8")

    mock_model_cls = MagicMock()
    monkeypatch.setattr(_transcribe, "WhisperModel", mock_model_cls)

    out_t, out_w = _transcribe.transcribe_audio(tmp_path / "audio.m4a", tmp_path)

    assert (out_t, out_w) == (transcript_path, words_path)
    mock_model_cls.assert_not_called()


def test_transcribe_audio_writes_artifacts_filters_blanks_reports_progress_and_releases_vram(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seg1 = SimpleNamespace(
        start=0.0,
        end=5.0,
        text=" Hola mundo ",
        words=[
            SimpleNamespace(word=" Hola", start=0.0, end=2.0),
            SimpleNamespace(word="   ", start=2.0, end=2.2),
            SimpleNamespace(word="mundo ", start=2.2, end=5.0),
        ],
    )
    seg2 = SimpleNamespace(start=5.5, end=10.0, text=" Fin ", words=None)
    fake_model = MagicMock()
    fake_model.transcribe.return_value = (iter([seg1, seg2]), SimpleNamespace(duration=10.0))

    monkeypatch.setattr(_transcribe, "WhisperModel", MagicMock(return_value=fake_model))
    monkeypatch.setattr(_transcribe, "_register_windows_cuda_dlls", lambda: None)

    progress_calls: list[tuple[float, float]] = []
    with patch.object(_transcribe.gc, "collect") as mock_gc:
        t_path, w_path = _transcribe.transcribe_audio(
            tmp_path / "audio.m4a",
            tmp_path,
            on_progress=lambda cur, tot: progress_calls.append((cur, tot)),
        )

    mock_gc.assert_called_once()
    segments = json.loads(t_path.read_text(encoding="utf-8"))
    words = json.loads(w_path.read_text(encoding="utf-8"))
    assert len(segments) == 2
    assert segments[0]["text"] == "Hola mundo"
    assert [w["word"] for w in words] == ["Hola", "mundo"]
    assert progress_calls == [(5.0, 10.0), (10.0, 10.0)]
