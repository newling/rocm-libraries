# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import os
import signal
import subprocess
import sys
from contextlib import suppress


def run_python_phase(script, args, *, env, stdout=None, stderr=None):
    """Let an interrupted Python phase clean up the client whose GPU lock it owns."""
    if os.name == "posix":
        # A worker started in the background may have inherited an ignored SIGINT.
        script = "import signal\nsignal.signal(signal.SIGINT, signal.default_int_handler)\n" + script
    command = [sys.executable, "-c", script, *args]
    if os.name != "posix":
        return subprocess.run(command, env=env, stdout=stdout, stderr=stderr)

    with subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr,
                          start_new_session=True) as phase:
        try:
            return subprocess.CompletedProcess(command, phase.wait())
        except BaseException:
            # subprocess.run kills the interpreter immediately. Give runClient a
            # chance to kill its detached client before the file lock is released.
            with suppress(ProcessLookupError):
                os.killpg(phase.pid, signal.SIGINT)
                try:
                    phase.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(phase.pid, signal.SIGKILL)
                    phase.wait()
            raise
