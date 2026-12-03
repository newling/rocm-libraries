# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ClientTimeout bounds a single-GPU client run (ROCM-33651).

runClient holds the per-GPU client lock while the client runs, so a client that
never exits used to stall every pytest worker on that GPU until the CI job's own
limit (13 h in one Math CI run). With ClientTimeout set, the client is killed,
its run counts as failed, and the lock is released.
"""

import os
import signal
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import MagicMock

import filelock
import pytest

import tensilelite.ClientWriter as cw

pytestmark = pytest.mark.unit

# Long enough that a client which is not killed makes the test fail on elapsed
# time, short enough that it does not hang the suite when the timeout is broken.
_HANG_SECONDS = 30


def _running(pid):
    """Whether pid is a live process; a zombie counts as dead."""
    try:
        with open(f"/proc/{pid}/stat") as stat:
            state = stat.read().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


def _setParameters(monkeypatch, timeout, lockPath=None):
    for key, value in {"CpuOnly": False, "ParallelGpuExecution": 1, "PinClocks": False,
                       "TimingInstrumentation": False, "MXScaleFormat": "",
                       "ClientExecutionLockPath": lockPath, "ClientTimeout": timeout}.items():
        monkeypatch.setitem(cw.globalParameters, key, value)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses signals and /proc")
def test_worker_deadline_stops_the_client_before_reusing_the_gpu(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "common"))
    from test_config import _call_helper_in_subprocess

    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "interrupt_phase.py").write_text(textwrap.dedent("""
        from pathlib import Path
        import tensilelite.ClientWriter as cw

        def run(client, output, lock, args):
            cw.globalParameters.update(PrebuiltClient=client, ClientTimeout=10, ClientExecutionLockPath=lock)
            cw.runClient(None, True, False, "c++", "cc", Path(output), configPaths=["one.ini"])
    """))
    pidFile = tmp_path / "pid"
    lock = tmp_path / "client.lock"
    client = tmp_path / "client"
    client.write_text(f"#!{sys.executable}\n" + textwrap.dedent(f"""
        import os, signal, time
        from pathlib import Path
        Path({str(pidFile)!r}).write_text(str(os.getpid()))
        os.kill({os.getpid()}, signal.SIGUSR1)
        time.sleep(15)
    """))
    client.chmod(0o755)

    def interrupt(signum, frame):
        raise TimeoutError("worker deadline")

    previous = signal.signal(signal.SIGUSR1, interrupt)
    try:
        with pytest.raises(TimeoutError, match="worker deadline"):
            _call_helper_in_subprocess("interrupt_phase", "run", str(client), str(tmp_path), str(lock), [])
        pid = int(pidFile.read_text())
        with filelock.FileLock(lock, timeout=0):
            deadline = time.monotonic() + 1
            while _running(pid) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not _running(pid), "the GPU lock is available while its previous client is still running"
    finally:
        signal.signal(signal.SIGUSR1, previous)
        if pidFile.exists():
            try:
                os.kill(int(pidFile.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="reads process state from /proc")
def test_hung_client_is_killed_and_its_run_fails(tmp_path, monkeypatch):
    """The client is a grandchild (runClient -> run.sh -> client), so killing run.sh alone is not enough."""
    pidFile = tmp_path / "client.pid"
    client = tmp_path / "hung_client.py"
    client.write_text(textwrap.dedent(f"""
        import os, time
        open({str(pidFile)!r}, "w").write(str(os.getpid()))
        time.sleep({_HANG_SECONDS})
        """))
    monkeypatch.setattr(cw, "getClientExecutablePath", lambda: f"{sys.executable} {client}")
    lockPath = str(tmp_path / "client.lock")
    _setParameters(monkeypatch, timeout=2, lockPath=lockPath)
    ini = tmp_path / "ClientParameters.ini"
    ini.write_text(f"results-file={tmp_path / 'results.csv'}\n")

    start = time.monotonic()
    rc = cw.runClient(None, True, False, "c++", "cc", tmp_path, configPaths=[str(ini)])
    elapsed = time.monotonic() - start

    assert rc != 0
    assert elapsed < _HANG_SECONDS / 2
    pid = int(pidFile.read_text())
    deadline = time.monotonic() + 5
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _running(pid), "the client outlived its timeout and still holds the GPU"
    # Another pytest worker on the same GPU can take the client lock.
    lock = filelock.FileLock(lockPath)
    lock.acquire(timeout=0)
    lock.release()


def _mockRunClient(tmp_path, monkeypatch, communicate):
    proc = MagicMock(pid=12345, returncode=0)
    proc.communicate.side_effect = communicate
    popen = MagicMock(return_value=proc)
    monkeypatch.setattr(cw.subprocess, "Popen", popen)
    monkeypatch.setattr(cw, "writeRunScript", lambda *args: str(tmp_path / "run.sh"))
    return lambda: cw.runClient(None, True, False, "c++", "cc", tmp_path, configPaths=["A.ini"]), popen, proc


def test_no_timeout_by_default_keeps_the_client_in_our_session(tmp_path, monkeypatch):
    """ClientTimeout=0 leaves the launch as it was: no deadline, and a terminal Ctrl-C still reaches the client."""
    _setParameters(monkeypatch, timeout=0)
    run, popen, proc = _mockRunClient(tmp_path, monkeypatch, lambda timeout=None: (None, None))

    assert run() == 0
    assert popen.call_args.kwargs["start_new_session"] is False
    proc.communicate.assert_called_once_with(timeout=None)


def test_timeout_fails_even_if_run_sh_exits_zero_before_the_kill(tmp_path, monkeypatch):
    _setParameters(monkeypatch, timeout=60)

    def timesOut(timeout=None):
        raise cw.subprocess.TimeoutExpired("run.sh", timeout)

    run, _, proc = _mockRunClient(tmp_path, monkeypatch, timesOut)
    monkeypatch.setattr(cw, "_killClientProcessGroup", lambda process: None)

    assert run() != 0
    assert proc.returncode == 0


def test_windows_kill_takes_the_whole_process_tree(monkeypatch):
    """Windows has no process groups here, so the kill must name the tree, not only run.bat."""
    taskkill = MagicMock(return_value=cw.subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(cw.subprocess, "run", taskkill)
    monkeypatch.setattr(cw.os, "name", "nt")
    proc = MagicMock(pid=4321)

    cw._killClientProcessGroup(proc)

    assert taskkill.call_args.args == (["taskkill", "/F", "/T", "/PID", "4321"],)
    proc.kill.assert_not_called()
    proc.wait.assert_called_once()


@pytest.mark.skipif(os.name != "posix", reason="the POSIX benchmark script pins the clocks")
def test_killed_benchmark_resets_clocks_before_unlocking(tmp_path, monkeypatch):
    lockPath = str(tmp_path / "client.lock")
    _setParameters(monkeypatch, timeout=1, lockPath=lockPath)
    monkeypatch.setitem(cw.globalParameters, "PinClocks", True)
    monkeypatch.setitem(cw.globalParameters, "AMDSMIPath", "amd-smi")
    run, _, _ = _mockRunClient(tmp_path, monkeypatch, cw.subprocess.TimeoutExpired("run.sh", 1))
    monkeypatch.setattr(cw, "_killClientProcessGroup", lambda process: None)
    resets = []

    def recordReset(command, **kwargs):
        with pytest.raises(filelock.Timeout):
            filelock.FileLock(lockPath).acquire(timeout=0)
        resets.append(command)

    monkeypatch.setattr(cw.subprocess, "call", recordReset)
    assert run() != 0
    assert [cmd[-5:] for cmd in resets] == [["reset", "-g", "0", "--clocks", "--fans"]]


def test_failed_taskkill_does_not_wait_for_a_live_wrapper(monkeypatch):
    result = cw.subprocess.CompletedProcess(["taskkill"], 5)
    monkeypatch.setattr(cw.subprocess, "run", lambda *args, **kwargs: result)
    monkeypatch.setattr(cw.os, "name", "nt")
    proc = MagicMock(pid=4321)
    proc.poll.return_value = None

    with pytest.raises(cw.subprocess.CalledProcessError) as error:
        cw._killClientProcessGroup(proc)
    assert error.value.returncode == 5
    proc.wait.assert_not_called()


def test_interrupt_under_timeout_kills_the_client_group(tmp_path, monkeypatch):
    """In its own session the client misses a terminal Ctrl-C, so runClient kills the group before re-raising."""
    _setParameters(monkeypatch, timeout=60)

    def interrupted(timeout=None):
        raise KeyboardInterrupt

    run, popen, proc = _mockRunClient(tmp_path, monkeypatch, interrupted)
    kill = MagicMock()
    monkeypatch.setattr(cw, "_killClientProcessGroup", kill)

    with pytest.raises(KeyboardInterrupt):
        run()
    assert popen.call_args.kwargs["start_new_session"] is True
    kill.assert_called_once_with(proc)
