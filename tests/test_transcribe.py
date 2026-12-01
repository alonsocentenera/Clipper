"""Offline tests for Windows CUDA DLL registration in transcribe.py."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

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
