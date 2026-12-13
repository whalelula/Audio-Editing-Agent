"""Audio and structured-output requests aligned to v2 RemoteTransport."""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import re

import httpx

from speech_agent.perception.errors import PerceptionError
from speech_agent.perception.config import resolve_qwen
from speech_agent.perception.regions import wav_bytes


class RemoteTransport:
    """Aligned v2 Thinker protocol: audio_url, nonstreaming httpx, no retries, strict json_schema."""
    def __init__(self, config, *, transport=None):
        self.config = config
        self._transport = transport

    def check_credentials(self):
        name = self.config.get('api_key_env')
        if name:
            key = os.environ.get(name)
            if not key:
                raise PerceptionError(f'Qwen API key environment variable {name} is unset or empty')
            if not re.fullmatch(r'[!-~]+', key):
                raise PerceptionError(f'Invalid Bearer token in Qwen environment variable {name}')

    def _fetch_json(self, method, route, *, timeout, **kwargs):
        name = self.config.get('api_key_env')
        headers = {}
        if name:
            key = os.environ.get(name)
            if not key:
                raise PerceptionError(f'Qwen API key environment variable {name} is unset or empty')
            if not re.fullmatch(r'[!-~]+', key):
                raise PerceptionError(f'Invalid Bearer token in Qwen environment variable {name}')
            headers['Authorization'] = 'Bearer ' + key
        try:
            with httpx.Client(trust_env=False, timeout=timeout, transport=self._transport, headers=headers) as client:
                response = client.request(method, self.config['base_url'].rstrip('/') + route, **kwargs)
                if response.is_error:
                    detail = '' if name else ': ' + response.text[:2000]
                    raise PerceptionError(f'Remote Qwen HTTP {response.status_code}{detail}')
                return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            if name:
                raise PerceptionError(f'Remote Qwen {route} failed: {type(exc).__name__}') from None
            raise

    def _request(self, messages, temperature, *, response_format=None):
        payload = {
            'model': self.config['model'],
            'messages': messages,
            'stream': False,
            'max_tokens': self.config['max_tokens'],
            'temperature': temperature,
        }
        if response_format is not None:
            payload['response_format'] = response_format
        try:
            data = self._fetch_json('POST', '/chat/completions', timeout=self.config['timeout_seconds'], json=payload)
            choice = data['choices'][0]
            if choice.get('finish_reason') != 'stop':
                reason = choice.get('finish_reason')
                if self.config.get('api_key_env') and reason not in ('length', 'tool_calls', 'content_filter'):
                    reason = 'unexpected'
                raise PerceptionError(f'Remote Qwen incomplete response: finish_reason={reason}')
            if choice['message'].get('tool_calls'):
                raise PerceptionError('Remote Qwen returned unexpected tool calls')
            text = choice['message']['content']
            if not isinstance(text, str) or not text.strip():
                raise PerceptionError('Remote Qwen returned no text')
            return text.strip()
        except PerceptionError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise PerceptionError(f'Remote Qwen request/response failed: {type(exc).__name__}: {exc}') from exc

    def audio_json_once(self, prompt_or_context, audio_paths, schema, *, system=None, schema_name='omni_review'):
        """Send labeled native WAV clips and enforce strict JSON schema with zero repair retries."""
        text_body = (prompt_or_context if isinstance(prompt_or_context, str)
                     else json.dumps(prompt_or_context, ensure_ascii=False))
        content = [{'type': 'text', 'text': text_body}]
        for role, path in audio_paths.items():
            data = base64.b64encode(wav_bytes(path)).decode('ascii')
            content.extend([
                {'type': 'text', 'text': f'Audio: {role}'},
                {'type': 'audio_url', 'audio_url': {'url': 'data:audio/wav;base64,' + data}},
            ])
        messages = []
        if system:
            messages.append({'role': 'system', 'content': system})
        messages.append({'role': 'user', 'content': content})
        reply = self._request(
            messages,
            self.config['temperature'],
            response_format={
                'type': 'json_schema',
                'json_schema': {
                    'name': schema_name,
                    'strict': True,
                    'schema': schema,
                },
            },
        )
        fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', reply, re.DOTALL | re.IGNORECASE)
        return json.loads(fenced.group(1) if fenced else reply)

    def _audio_request(self, path, prompt, temperature):
        data = base64.b64encode(wav_bytes(path)).decode('ascii')
        return self._request([{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': prompt},
                {'type': 'audio_url', 'audio_url': {'url': 'data:audio/wav;base64,' + data}},
            ],
        }], temperature)

    def text(self, path, prompt):
        return self._audio_request(path, prompt, self.config['text_temperature'])

    def check_connection(self):
        try:
            models = self._fetch_json('GET', '/models', timeout=5)['data']
            if self.config['model'] not in {item['id'] for item in models}:
                raise PerceptionError(f'Remote Qwen model {self.config["model"]} is not advertised by /models')
            return {'provider': 'remote', 'base_url': self.config['base_url'], 'model': self.config['model'], 'ready': True}
        except PerceptionError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise PerceptionError(f'Remote Qwen unavailable at {self.config["base_url"]}; check the configured endpoint: {exc}') from exc


def create_transport(selected):
    if selected['provider'] != 'remote':
        raise ValueError('editing-agent-v1 aligns Qwen transport to v2 RemoteTransport (set qwen.provider = "remote")')
    return RemoteTransport(selected)


def check_qwen_connection(config):
    return RemoteTransport(resolve_qwen(config)).check_connection()
