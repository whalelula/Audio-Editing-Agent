"""One conservative structured text-LLM call shared by Stable Audio tools."""
from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from speech_agent.models.errors import InvalidModelRequest


class StablePromptEnhancer:
    def __init__(self, pe_config, deepseek):
        self.rules = deepcopy(pe_config) if isinstance(pe_config, dict) else json.loads(Path(pe_config).read_text(encoding='utf-8'))
        if self.rules.get('version') != 1 or not self.rules.get('system_prompt'):
            raise ValueError('Invalid Stable Audio PE configuration')
        self.deepseek = deepseek

    def enhance(self, request):
        instruction = request.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip():
            raise InvalidModelRequest('Stable Audio instruction must be nonempty')
        key = os.environ.get(self.deepseek.get('api_key_env', 'DEEPSEEK_API_KEY'))
        if not key:
            raise ValueError('Missing DeepSeek credential for Stable Audio PE')
        context = {name: request[name] for name in (
            'instruction', 'operation', 'target_duration', 'strength', 'regions',
            'source_description', 'seed') if name in request and request[name] is not None}
        model = self.deepseek.get('model', 'deepseek-chat')
        payload = {
            'model': model,
            'messages': [{'role': 'system', 'content': self.rules['system_prompt']},
                         {'role': 'user', 'content': json.dumps(context, ensure_ascii=False, allow_nan=False)}],
            'response_format': {'type': 'json_object'},
            'temperature': self.rules.get('temperature', 0),
            'max_tokens': self.rules.get('max_tokens', 1200),
        }
        url = self.deepseek.get('base_url', 'https://api.deepseek.com').rstrip('/') + '/chat/completions'
        call = Request(url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                       headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with urlopen(call, timeout=float(self.deepseek.get('timeout', 120))) as response:
                envelope = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f'Stable Audio PE request failed: HTTP {exc.code}') from None
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f'Stable Audio PE request failed: {type(exc).__name__}') from None
        except (ValueError, UnicodeError):
            raise InvalidModelRequest('Stable Audio PE response is not valid JSON') from None
        try:
            content = envelope['choices'][0]['message']['content']
            parsed = json.loads(content)
        except (KeyError, IndexError, TypeError, ValueError):
            raise InvalidModelRequest('Stable Audio PE did not return a JSON task object') from None
        if (not isinstance(parsed, dict) or set(parsed) != {'supported', 'prompt', 'reason'}
                or not isinstance(parsed['supported'], bool) or not isinstance(parsed['reason'], str)):
            raise InvalidModelRequest('Stable Audio PE returned an invalid task structure')
        if not parsed['supported']:
            raise InvalidModelRequest('Stable Audio PE rejected request: ' + (parsed['reason'] or 'unsupported or underspecified task'))
        if not isinstance(parsed['prompt'], str) or not parsed['prompt'].strip():
            raise InvalidModelRequest('Stable Audio PE must return a nonempty prompt')
        usage = envelope.get('usage', {})
        usage = {name: value for name, value in usage.items()
                 if name in {'prompt_tokens', 'completion_tokens', 'total_tokens'}
                 and isinstance(value, int) and not isinstance(value, bool)} if isinstance(usage, dict) else {}
        prompt = parsed['prompt'].strip()
        return {'prompt': prompt, 'metadata': {
            'instruction': instruction, 'prompt': prompt,
            'model': model, 'usage': usage, 'rules_version': self.rules['version'],
        }}
