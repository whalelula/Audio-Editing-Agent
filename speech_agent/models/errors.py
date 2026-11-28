"""Credential redaction shared by engine protocol errors and diagnostic tracebacks."""
from __future__ import annotations

import os
from collections.abc import Mapping


class InvalidModelRequest(ValueError):
    """Request or prompt preparation was rejected before model inference."""


class InvalidModelOutput(ValueError):
    """Inference completed, but its generated output is unusable for this request."""


class FatalEngineError(RuntimeError):
    """A poisoned runtime must be unloaded with all its owned subprocesses."""


def redact_secrets(text: str, request: dict, environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    names = {'DEEPSEEK_API_KEY', 'LLM_API_KEY', 'OPENAI_API_KEY'}
    values = set()
    def collect(settings):
        if isinstance(settings, dict):
            if isinstance(settings.get('api_key_env'), str):
                names.add(settings['api_key_env'])
            if isinstance(settings.get('api_key'), str):
                values.add(settings['api_key'])
            for value in settings.values():
                if isinstance(value,dict):
                    collect(value)
    for section in ('dsh', 'deepseek'):
        collect(request.get(section,{}))
    values.update(environ.get(name, '') for name in names)
    cleaned = str(text)
    # Replace longer values first so one key that prefixes another cannot expose a suffix.
    for secret in sorted((value for value in values if value), key=len, reverse=True):
        cleaned = cleaned.replace(secret, '[REDACTED]')
    return cleaned
