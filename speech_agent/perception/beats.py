"""Optional, cancellable CPU beat perception using a local BeatThis checkpoint."""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import sys
import threading

from speech_agent.models import EngineError, EngineTimeout, JsonlWorker
from speech_agent.models.errors import redact_secrets
from speech_agent.perception.qwen import PerceptionError


class BoundedBeatPerception:
    """Lazily start a local model worker; missing optional setup fails only on use."""

    def __init__(self, config: dict):
        self.config = dict(config)
        self.timeout = float(self.config.get('timeout_seconds', 120))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('BeatThis timeout_seconds must be positive and finite')
        self._closed = threading.Event()
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
        self._worker = JsonlWorker(
            [self.config.get('python') or sys.executable, Path(__file__).with_name('beat_worker.py')],
            timeout=self.timeout, env=env,
        )

    def analyze(self, path):
        if self._closed.is_set():
            raise PerceptionError('BeatThis operation was cancelled')
        checkpoint = self.config.get('checkpoint')
        if not checkpoint or not Path(checkpoint).expanduser().is_file():
            raise PerceptionError('BeatThis requires beats.checkpoint pointing to an existing local checkpoint; no automatic download')
        if not shutil.which(self._worker.command[0]):
            raise PerceptionError('BeatThis beats.python must point to an executable Python with beat_this installed')
        try:
            return self._worker.request({
                'op': 'analyze', 'checkpoint': str(Path(checkpoint).expanduser().resolve()),
                'path': str(Path(path).expanduser().resolve()),
            }, cancellation=self._closed)
        except EngineTimeout as exc:
            raise PerceptionError(f'BeatThis whole-operation deadline exceeded ({self.timeout:g}s); worker terminated') from exc
        except (EngineError, OSError) as exc:
            raise PerceptionError(redact_secrets(str(exc), {})) from exc

    def cancel(self):
        self._closed.set()
        self._worker.cancel()

    def close(self):
        self.cancel()
