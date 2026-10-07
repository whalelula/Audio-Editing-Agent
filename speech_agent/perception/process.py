"""Killable process boundary for complete Qwen operations, including SDK retries."""
from __future__ import annotations

import math
import copy
import os
from pathlib import Path
import sys
import threading

from speech_agent.models import EngineError, EngineTimeout, JsonlWorker
from speech_agent.models.errors import redact_secrets
from speech_agent.perception.qwen import PerceptionError
from speech_agent.perception.config import resolve_qwen


class BoundedQwenPerception:
    """Same perception API with a wall-clock deadline and cancellable network I/O."""

    def __init__(self, config: dict):
        self.selected = resolve_qwen(config)
        self._credential_config = copy.deepcopy(config)
        self.config = copy.deepcopy(config)
        self.timeout = float(self.config.pop('total_timeout_seconds', 600))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('Qwen total_timeout_seconds must be positive and finite')
        log_path = self.config.pop('worker_log', None)
        self.config.pop('api_key_file', None)  # Runtime entrypoint loads it into the environment.
        for provider in ('remote','cloud'):
            if isinstance(self.config.get(provider),dict):
                self.config[provider].pop('api_key_file',None)
        env = os.environ.copy()
        self._secrets = {'qwen': self.selected}
        self._closed = threading.Event()
        self._worker = JsonlWorker([sys.executable, str(Path(__file__).with_name('worker.py'))],
                                   timeout=self.timeout, log_path=log_path, env=env)

    def _request(self, operation, **arguments):
        if self._closed.is_set():
            raise PerceptionError('Qwen operation was cancelled')
        try:
            from speech_agent.configuration.loader import load_credentials
            credentials = load_credentials({'qwen': self._credential_config})
            if credentials.get('qwen') is False:
                raise PerceptionError('Missing Qwen API credentials: ' + self.selected['api_key_env'])
            self._worker.env = os.environ.copy()
            return self._worker.request({'op': operation, 'config': self.config, 'arguments': arguments})
        except EngineTimeout as exc:
            raise PerceptionError(f'Qwen whole-operation deadline exceeded ({self.timeout:g}s); worker terminated') from exc
        except EngineError as exc:
            raise PerceptionError(redact_secrets(str(exc), self._secrets)) from exc

    def listen(self, path, question):
        return self._request('listen', path=str(path), question=question)

    def review(self, path, criteria, reference_path=None):
        try:
            return self._request('review', path=str(path), criteria=criteria,
                                 reference_path=str(reference_path) if reference_path else None)
        except (PerceptionError, ValueError, OSError) as exc:
            return {'status': 'judge_error', 'instruction_satisfied': None, 'unintended_changes': [],
                    'evidence': [redact_secrets(str(exc), self._secrets)], 'suggested_correction': None,
                    'windows': [], 'model': self.selected['model'], 'provider': self.selected['provider']}

    def transcribe(self, path):
        return self._request('transcribe', path=str(path))

    def cancel(self):
        self._closed.set()
        self._worker.cancel()

    def close(self):
        self.cancel()
