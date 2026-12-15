import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.process import (
    _ACTIVE_PROCS,
    atomic_write_text,
    register_process,
    run_cancellable,
    terminate_active_processes,
    unregister_process,
)


def test_run_cancellable_success_returns_completed_process() -> None:
    res = run_cancellable([sys.executable, "-c", "print('ok')"], check=True, stdout=subprocess.PIPE)
    assert res.returncode == 0
    assert b"ok" in res.stdout
    assert not _ACTIVE_PROCS


def test_run_cancellable_check_raises_called_process_error() -> None:
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        run_cancellable([sys.executable, "-c", "import sys; sys.exit(3)"], check=True)
    assert exc_info.value.returncode == 3
    assert not _ACTIVE_PROCS


def test_run_cancellable_terminates_child_on_keyboard_interrupt() -> None:
    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    fake_proc.communicate.side_effect = KeyboardInterrupt

    with patch("src.process.subprocess.Popen", return_value=fake_proc):
        with pytest.raises(KeyboardInterrupt):
            run_cancellable(["ffmpeg", "-version"])

    fake_proc.terminate.assert_called_once()
    fake_proc.wait.assert_called()
    assert fake_proc not in _ACTIVE_PROCS


def test_terminate_active_processes_escalates_to_kill_on_timeout() -> None:
    proc = MagicMock()
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="ffmpeg", timeout=0.1), None]

    register_process(proc)
    try:
        terminate_active_processes(timeout=0.05)
    finally:
        unregister_process(proc)

    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()


def test_atomic_write_text_replaces_target_without_leaving_tmp(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "clips.json"
    atomic_write_text(target, "[]")

    assert target.read_text(encoding="utf-8") == "[]"
    assert not target.with_name("clips.json.tmp").exists()


def test_atomic_write_text_cleans_tmp_on_replace_failure(tmp_path: Path) -> None:
    target = tmp_path / "clips.json"
    with patch("src.process.os.replace", side_effect=OSError("disk error")):
        with pytest.raises(OSError, match="disk error"):
            atomic_write_text(target, "[]")

    assert not target.exists()
    assert not target.with_name("clips.json.tmp").exists()
