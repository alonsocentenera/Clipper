from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()
_LOCK = threading.Lock()


def register_process(proc: subprocess.Popen[Any]) -> None:
    """Track a running child process so signal handlers can terminate it cleanly."""
    with _LOCK:
        _ACTIVE_PROCS.add(proc)


def unregister_process(proc: subprocess.Popen[Any]) -> None:
    with _LOCK:
        _ACTIVE_PROCS.discard(proc)


def _stop_process(proc: subprocess.Popen[Any], timeout: float = 1.5) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass


def terminate_active_processes(timeout: float = 1.5) -> None:
    """Terminate all tracked child processes, escalating to kill if they ignore SIGTERM."""
    # Use a bounded lock acquire so a signal interrupting _LOCK never deadlocks.
    acquired = _LOCK.acquire(timeout=0.2)
    try:
        procs = list(_ACTIVE_PROCS)
    finally:
        if acquired:
            _LOCK.release()

    alive = [proc for proc in procs if proc.poll() is None]
    for proc in alive:
        try:
            proc.terminate()
        except OSError:
            pass

    deadline = time.monotonic() + timeout
    for proc in alive:
        remaining = max(0.0, deadline - time.monotonic())
        if proc.poll() is not None:
            continue
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass


def run_cancellable(
    cmd: Sequence[str],
    *,
    check: bool = False,
    stdout: Any = None,
    stderr: Any = None,
) -> subprocess.CompletedProcess[Any]:
    """Run a subprocess tracked in the active registry and kill it on cancellation."""
    cmd_list = list(cmd)
    proc = subprocess.Popen(cmd_list, stdout=stdout, stderr=stderr)
    register_process(proc)
    try:
        out, err = proc.communicate()
    except KeyboardInterrupt:
        _stop_process(proc)
        raise
    finally:
        unregister_process(proc)

    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd_list, output=out, stderr=err)
    return subprocess.CompletedProcess(cmd_list, proc.returncode, stdout=out, stderr=err)


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text to a temporary sibling file and atomically replace the target path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        tmp.write_text(content, encoding=encoding)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
