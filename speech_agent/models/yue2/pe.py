"""DeepSeek Prompt Enhancer for YuE2 generation and score-conditioned editing."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from speech_agent.models.score_timing import abc_summary
from speech_agent.models.yue2.contracts import (
    COT_MODES, EDIT_TASKS, GENERATE_TASKS, validate_pe_input, validate_request,
)


def _is_instrumental_lyrics(lyrics: str) -> bool:
    stripped = re.sub(r'\[[A-Za-z0-9_ -]+\]', '', lyrics or '').strip()
    return not stripped


_META_STYLE_PATTERNS = (
    re.compile(r'\btranspos(?:e|ed|ing)\b', re.IGNORECASE),
    re.compile(r'\bcover\s+this\b', re.IGNORECASE),
    re.compile(r'\breharmoniz(?:e|ed|ing|ation)\b', re.IGNORECASE),
    re.compile(r'\bgenerate\s+a\s+song\b', re.IGNORECASE),
    re.compile(r'\bcot\s*=\s*(?:full|melody|off)\b', re.IGNORECASE),
    re.compile(r'\brebuild\s+this\b', re.IGNORECASE),
)
_BPM_TAG_RE = re.compile(r'\b(\d{2,3})\s*bpm\b', re.IGNORECASE)
_SLOW_STYLE_RE = re.compile(r'\b(?:slow|slow-burning|ballad)\b', re.IGNORECASE)


def _clean_style(style: str) -> str:
    """Deterministic cleanup for PE style tags: strip meta-instructions, dedupe, drop conflicting BPM."""
    raw_tags = [part.strip() for part in (style or '').split(',') if part.strip()]
    cleaned = []
    seen = set()
    for tag in raw_tags:
        if any(pat.search(tag) for pat in _META_STYLE_PATTERNS):
            continue
        key = re.sub(r'\s+', ' ', tag.lower())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(tag)

    has_slow = any(_SLOW_STYLE_RE.search(tag) for tag in cleaned)
    if has_slow:
        filtered = []
        for tag in cleaned:
            m = _BPM_TAG_RE.search(tag)
            if m and int(m.group(1)) >= 140:
                continue
            filtered.append(tag)
        if filtered:
            cleaned = filtered

    return ', '.join(cleaned) if cleaned else (style or '').strip()


class YuEPromptEnhancer:
    def __init__(self, pe_config, deepseek):
        self.rules = (deepcopy(pe_config) if isinstance(pe_config, dict)
                      else json.loads(Path(pe_config).read_text(encoding='utf-8')))
        if self.rules.get('version') != 1 or not self.rules.get('system_prompt'):
            raise ValueError('Invalid YuE2 PE configuration')
        self.deepseek = deepseek

    def enhance(self, request):
        validated = validate_pe_input(
            request.get('instruction'),
            operation=request.get('operation', 'generate'),
            style=request.get('style'),
            lyrics=request.get('lyrics'),
            cot=request.get('cot'),
            abc=request.get('abc'),
            instrumental=request.get('instrumental'),
            source_description=request.get('source_description'),
            cfg_scale=request.get('cfg_scale'),
            seed=request.get('seed', 831001),
            semantic_temperature=request.get('semantic_temperature'),
        )
        key = os.environ.get(self.deepseek.get('api_key_env', 'DEEPSEEK_API_KEY'))
        if not key:
            raise ValueError('Missing DeepSeek credential for YuE2 PE')

        has_abc = validated['abc'] is not None
        context = {
            'operation': validated['operation'],
            'instruction': validated['instruction'],
            'seed': validated['seed'],
            'has_abc': has_abc,
        }
        for field in ('style', 'lyrics', 'instrumental', 'cot', 'source_description', 'cfg_scale'):
            if validated[field] is not None:
                context[field] = validated[field]
        if has_abc:
            context['abc_summary'] = abc_summary(validated['abc'])

        model = self.deepseek.get('model', 'deepseek-chat')
        payload = {
            'model': model,
            'messages': [
                {'role': 'system', 'content': self.rules['system_prompt']},
                {'role': 'user', 'content': json.dumps(context, ensure_ascii=False, allow_nan=False)},
            ],
            'response_format': {'type': 'json_object'},
            'temperature': self.rules.get('temperature', 0),
            'max_tokens': self.rules.get('max_tokens', 4096),
        }
        url = self.deepseek.get('base_url', 'https://api.deepseek.com').rstrip('/') + '/chat/completions'
        call = Request(url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                       headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            with urlopen(call, timeout=float(self.deepseek.get('timeout', 120))) as response:
                envelope = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f'YuE2 PE request failed: HTTP {exc.code}') from None
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f'YuE2 PE request failed: {type(exc).__name__}') from None
        except (ValueError, UnicodeError):
            raise ValueError('YuE2 PE response is not valid JSON') from None

        try:
            parsed = json.loads(envelope['choices'][0]['message']['content'])
        except (KeyError, IndexError, TypeError, ValueError):
            raise ValueError('YuE2 PE did not return a JSON task object') from None

        expected = {'supported', 'task_type', 'reason', 'style', 'lyrics',
                    'lyrics_change_requested', 'cot'}
        if (not isinstance(parsed, dict) or set(parsed) != expected
                or not isinstance(parsed['supported'], bool)
                or not isinstance(parsed['task_type'], str)
                or not isinstance(parsed['reason'], str)
                or not isinstance(parsed['style'], str)
                or not isinstance(parsed['lyrics'], str)
                or not isinstance(parsed['lyrics_change_requested'], bool)
                or parsed['cot'] not in COT_MODES):
            raise ValueError('YuE2 PE returned an invalid task structure')
        if not parsed['supported']:
            raise ValueError('YuE2 PE rejected request: ' + (parsed['reason'] or 'unsupported task'))

        allowed_tasks = GENERATE_TASKS if validated['operation'] == 'generate' else EDIT_TASKS
        if parsed['task_type'] not in allowed_tasks:
            raise ValueError(f"YuE2 PE task {parsed['task_type']} does not match operation {validated['operation']}")

        style = _clean_style(parsed['style'].strip())
        if not style:
            raise ValueError('YuE2 PE style must be nonempty')

        cot = validated['cot'] if validated['cot'] is not None else parsed['cot']
        if (validated['operation'] == 'edit' or has_abc) and cot == 'off':
            raise ValueError('YuE2 edit or score-conditioned generation requires cot full or melody')

        if validated['lyrics'] is not None and not parsed['lyrics_change_requested']:
            lyrics = validated['lyrics']
        else:
            lyrics = parsed['lyrics']
        if not isinstance(lyrics, str) or not lyrics.strip():
            raise ValueError('YuE2 PE lyrics must be nonempty')

        if validated['instrumental'] is True:
            if validated['lyrics'] is not None and not parsed['lyrics_change_requested'] and not _is_instrumental_lyrics(validated['lyrics']):
                raise ValueError('YuE2 instrumental=True conflicts with vocal lyrics')
            if not _is_instrumental_lyrics(lyrics):
                lyrics = '[Instrumental]'
        elif validated['instrumental'] is False and _is_instrumental_lyrics(lyrics):
            raise ValueError('YuE2 instrumental=False requires vocal lyrics')

        final = validate_request(
            style, lyrics, cot=cot, abc=validated['abc'],
            cfg_scale=validated['cfg_scale'], seed=validated['seed'],
        )
        usage = envelope.get('usage', {})
        usage = ({k: v for k, v in usage.items()
                  if k in {'prompt_tokens', 'completion_tokens', 'total_tokens'}
                  and isinstance(v, int) and not isinstance(v, bool) and v >= 0}
                 if isinstance(usage, dict) else {})
        prepared = {'style': final['style'], 'lyrics': final['lyrics'], 'cot': final['cot']}
        return {
            **final,
            'task_type': parsed['task_type'],
            'metadata': {
                'instruction': validated['instruction'],
                'operation': validated['operation'],
                'task_type': parsed['task_type'],
                'model': model,
                'usage': usage,
                'rules_version': self.rules['version'],
                'prepared_params': deepcopy(prepared),
            },
        }
