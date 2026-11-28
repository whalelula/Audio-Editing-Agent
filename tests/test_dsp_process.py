"""Real children exercise pipe draining, cancellation, timeout and process reaping."""
from concurrent.futures import ThreadPoolExecutor
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest


def processor():
    name = 'speech_agent.audio.process'
    assert importlib.util.find_spec(name) is not None, 'Missing cancellable DSP process owner'
    return importlib.import_module(name).DSPProcess()


def wait_for_pid(path):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if path.exists() and path.read_text().strip():
            return int(path.read_text())
        time.sleep(.01)
    pytest.fail('Controlled child did not start')


def test_process_drains_large_pipes_while_writing_input():
    runner = processor()
    code = "import sys; sys.stderr.buffer.write(b'e'*1048576); sys.stdout.buffer.write(b'o'*1048576); data=sys.stdin.buffer.read(); sys.stdout.buffer.write(str(len(data)).encode())"
    result = runner.run([sys.executable, '-c', code], input=b'i' * 1048576, timeout=5)
    assert result.returncode == 0
    assert result.stdout == b'o' * 1048576 + b'1048576'
    assert result.stderr == b'e' * 1048576
    runner.close()


def test_cancel_reaps_running_child_and_disallows_late_work(tmp_path):
    runner = processor()
    ready = tmp_path / 'pid'
    code = "import os,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(str(os.getpid())); sys.stdout.buffer.write(b'x'*1048576); sys.stdout.flush(); time.sleep(60)"
    with ThreadPoolExecutor(max_workers=1) as threads:
        task = threads.submit(runner.run, [sys.executable, '-c', code, str(ready)], input=b'', timeout=10)
        try:
            pid = wait_for_pid(ready)
            started = time.monotonic()
            runner.cancel()
            with pytest.raises(RuntimeError, match='cancelled'):
                task.result(timeout=3)
            assert time.monotonic() - started < 3
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            runner.close()
    with pytest.raises(RuntimeError, match='cancelled'):
        runner.run([sys.executable, '-c', 'pass'], input=b'')
    next_turn = processor()
    assert next_turn.run([sys.executable, '-c', 'print(42)'], input=b'').stdout == b'42\n'
    next_turn.close()


def test_timeout_reaps_child_and_runner_remains_usable(tmp_path):
    runner = processor()
    ready = tmp_path / 'pid'
    code = "import os,sys,time; from pathlib import Path; Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"
    with pytest.raises(subprocess.TimeoutExpired):
        runner.run([sys.executable, '-c', code, str(ready)], input=b'', timeout=.2)
    pid = int(ready.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert runner.run([sys.executable, '-c', 'print(7)'], input=b'').stdout == b'7\n'
    runner.close()


def test_keyboard_interrupt_reaps_child(tmp_path, monkeypatch):
    runner = processor()
    communicate = subprocess.Popen.communicate
    children = []
    def interrupt_once(child, *args, **kwargs):
        if not children:
            children.append(child.pid)
            raise KeyboardInterrupt()
        return communicate(child, *args, **kwargs)
    monkeypatch.setattr(subprocess.Popen, 'communicate', interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        runner.run([sys.executable, '-c', 'import time; time.sleep(60)'], input=b'')
    with pytest.raises(ProcessLookupError):
        os.kill(children[0], 0)
    runner.close()


def test_process_finishes_input_after_child_initially_delays_reading():
    runner = processor()
    payload = b'a' * (256 * 1024)
    code = "import sys,time; time.sleep(.25); sys.stdout.buffer.write(sys.stdin.buffer.read())"
    try:
        result = runner.run([sys.executable, '-c', code], input=payload, timeout=2)
        assert result.returncode == 0
        assert result.stdout == payload
    finally:
        runner.close()
