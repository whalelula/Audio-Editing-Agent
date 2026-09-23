"""Killable process boundary for complete Qwen operations, including SDK retries."""
from __future__ import annotations

import math
import copy
import os
from pathlib import Path
import sys
import threading

from .engines import EngineError, EngineTimeout, JsonlWorker
from .engines.errors import redact_secrets
from .perception import PerceptionError
from .qwen_config import resolve_qwen


class BoundedQwenPerception:
    """Same perception API with a wall-clock deadline and cancellable network I/O."""

    def __init__(self, config: dict):
        self.selected = resolve_qwen(config)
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
        self._worker = JsonlWorker([sys.executable, str(Path(__file__).with_name('perception_worker.py'))],
                                   timeout=self.timeout, log_path=log_path, env=env)

    def _request(self, operation, **arguments):
        if self._closed.is_set():
            raise PerceptionError('Qwen operation was cancelled')
        try:
            return self._worker.request({'op': operation, 'config': self.config, 'arguments': arguments})
        except EngineTimeout as exc:
            raise PerceptionError(f'Qwen whole-operation deadline exceeded ({self.timeout:g}s); worker terminated') from exc
        except EngineError as exc:
            raise PerceptionError(redact_secrets(str(exc), self._secrets)) from exc

    def describe(self, path, instruction=''):
        return self._request('describe', path=str(path), instruction=instruction)

    def transcribe(self, path):
        return self._request('transcribe', path=str(path))

    def judge(self, original_path, candidate_path, instruction, stage='final'):
        try:
            return self._request('judge', original_path=str(original_path), candidate_path=str(candidate_path),
                                 instruction=instruction, stage=stage)
        except PerceptionError as exc:
            return {'status': 'judge_error', 'instruction_satisfied': None, 'unintended_changes': [],
                    'evidence': [str(exc)], 'suggested_correction': None, 'windows': [],
                    'model': self.selected['model'], 'provider':self.selected['provider'], 'stage': stage}

    def judge_generation(self, candidate_path, instruction, *, target_text=None, style=None,
                         reference_path=None, stage='final'):
        try:
            return self._request('judge_generation',candidate_path=str(candidate_path),instruction=instruction,
                target_text=target_text,style=style,reference_path=str(reference_path) if reference_path else None,stage=stage)
        except PerceptionError as exc:
            return {'status':'judge_error','instruction_satisfied':None,'unintended_changes':[],
                    'evidence':[str(exc)],'suggested_correction':None,'windows':[],'coverage_seconds':0,
                    'model':self.selected['model'],'provider':self.selected['provider'],'stage':stage}

    def cancel(self):
        self._closed.set()
        self._worker.cancel()

    def close(self):
        self.cancel()
