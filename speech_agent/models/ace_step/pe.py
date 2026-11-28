"""Always-on, text-only DeepSeek preparation for ACE-Step music conditions."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from speech_agent.models.errors import InvalidModelRequest

from speech_agent.models.ace_step.contracts import MUSIC_FIELDS, PARAMETERS, validate_operation


class AcePromptEnhancer:
    def __init__(self, pe_config, deepseek):
        self.rules = deepcopy(pe_config) if isinstance(pe_config, dict) else json.loads(Path(pe_config).read_text(encoding='utf-8'))
        if self.rules.get('version') != 1 or not self.rules.get('system_prompt'):
            raise ValueError('Invalid ACE-Step PE configuration')
        self.deepseek = deepseek

    def enhance(self, request):
        instruction = request.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip():
            raise InvalidModelRequest('ACE-Step instruction must be nonempty')
        key = os.environ.get(self.deepseek.get('api_key_env', 'DEEPSEEK_API_KEY'))
        if not key:
            raise ValueError('Missing DeepSeek credential for ACE-Step PE')
        # Local paths and audio never leave the worker in a PE request.
        names = (PARAMETERS - {'reference_audio_path'}) | {'instruction', 'operation', 'seed'}
        context = {name: request[name] for name in names if request.get(name) is not None}
        model = self.deepseek.get('model', 'deepseek-chat')
        payload = {'model': model,
                   'messages': [{'role': 'system', 'content': self.rules['system_prompt']},
                                {'role': 'user', 'content': json.dumps(context, ensure_ascii=False, allow_nan=False)}],
                   'response_format': {'type': 'json_object'}, 'temperature': self.rules.get('temperature', 0),
                   'max_tokens': self.rules.get('max_tokens', 4096)}
        url = self.deepseek.get('base_url', 'https://api.deepseek.com').rstrip('/') + '/chat/completions'
        call = Request(url, data=json.dumps(payload, ensure_ascii=False).encode(),
                       headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with urlopen(call, timeout=float(self.deepseek.get('timeout', 120))) as response:
                envelope = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f'ACE-Step PE request failed: HTTP {exc.code}') from None
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f'ACE-Step PE request failed: {type(exc).__name__}') from None
        except (ValueError, UnicodeError):
            raise InvalidModelRequest('ACE-Step PE response is not valid JSON') from None
        try:
            parsed = json.loads(envelope['choices'][0]['message']['content'])
        except (KeyError, IndexError, TypeError, ValueError):
            raise InvalidModelRequest('ACE-Step PE did not return a JSON task object') from None
        expected = MUSIC_FIELDS | {'supported', 'reason', 'caption', 'source_caption', 'lyrics_change_requested'}
        if (not isinstance(parsed, dict) or set(parsed) != expected or
                not isinstance(parsed['supported'], bool) or not isinstance(parsed['reason'], str) or
                not isinstance(parsed['lyrics_change_requested'], bool)):
            raise InvalidModelRequest('ACE-Step PE returned an invalid task structure')
        if not parsed['supported']:
            raise InvalidModelRequest('ACE-Step PE rejected request: ' + (parsed['reason'] or 'unsupported task'))
        for field in ('caption', 'lyrics', 'source_caption', 'keyscale', 'timesignature', 'vocal_language'):
            if not isinstance(parsed[field], str):
                raise InvalidModelRequest(f'ACE-Step PE {field} must be text')
        if not parsed['caption'].strip():
            raise InvalidModelRequest('ACE-Step PE caption must be nonempty')
        # Validate model-produced music metadata before explicit caller overrides.
        generated = {name: parsed[name] for name in MUSIC_FIELDS if parsed[name] not in ('', None)}
        validate_operation('text2music', None, target_duration=10, **generated)
        result = {name: parsed[name] for name in MUSIC_FIELDS | {'caption', 'source_caption'}}
        for field in MUSIC_FIELDS - {'lyrics'}:
            if request.get(field) is not None:
                result[field] = request[field]
        if request.get('lyrics') is not None and not parsed['lyrics_change_requested']:
            result['lyrics'] = request['lyrics']
        final_music = {name: result[name] for name in MUSIC_FIELDS if result[name] not in ('', None)}
        validate_operation('text2music', None, target_duration=10, **final_music)
        result['source_caption'] = request.get('source_description') or ''
        usage = envelope.get('usage', {})
        usage = {name: value for name, value in usage.items()
                 if name in {'prompt_tokens', 'completion_tokens', 'total_tokens'}
                 and isinstance(value, int) and not isinstance(value, bool) and value >= 0} if isinstance(usage, dict) else {}
        result['metadata'] = {'instruction': instruction, 'model': model, 'usage': usage,
                              'rules_version': self.rules['version'], 'conditions': deepcopy(result)}
        return result
