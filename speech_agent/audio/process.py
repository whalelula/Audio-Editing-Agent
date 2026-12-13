"""Bounded, cancellable subprocess ownership for CPU audio processing."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time


class DSPProcess:
    """One turn's processes; cancellation never takes the audio project's lock."""

    def __init__(self, *, own_group=True):
        self._own_group = own_group
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._children: set[subprocess.Popen] = set()

    def check_cancelled(self):
        if self._cancelled.is_set():
            raise RuntimeError('DSP processing was cancelled')

    def _kill(self, child):
        if child.poll() is None:
            try:
                if self._own_group:
                    os.killpg(child.pid, signal.SIGKILL)
                else:
                    child.kill()
            except ProcessLookupError:
                pass

    def cancel(self):
        with self._lock:
            self._cancelled.set()
            children = tuple(self._children)
        for child in children:
            self._kill(child)
        for child in children:
            child.wait(timeout=5)

    def close(self):
        self.cancel()

    def run(self, args, *, input: bytes, timeout: float = 300, env=None) -> subprocess.CompletedProcess:
        with self._lock:
            self.check_cancelled()
            child = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, start_new_session=self._own_group, env=env)
            self._children.add(child)
        deadline = time.monotonic() + timeout
        payload = input
        try:
            while True:
                self.check_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(args, timeout)
                try:
                    stdout, stderr = child.communicate(input=payload, timeout=min(.1, remaining))
                except subprocess.TimeoutExpired:
                    # communicate retains unsent input and accumulated output.
                    payload = None
                    continue
                self.check_cancelled()
                return subprocess.CompletedProcess(args, child.returncode, stdout, stderr)
        finally:
            try:
                self._kill(child)
                child.communicate()
            finally:
                with self._lock:
                    self._children.discard(child)
