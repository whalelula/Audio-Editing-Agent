"""Settings for deployed listening models."""
from __future__ import annotations
import math
import re
from urllib.parse import urlsplit

COMMON_DEFAULTS = {'window_seconds':60, 'max_inline_bytes':7000000, 'total_timeout_seconds':600}
REMOTE_DEFAULTS = {'base_url':'http://127.0.0.1:18001/v1', 'model':'Qwen3Omni-Instruct',
                   'timeout_seconds':300, 'max_tokens':4096, 'temperature':0.0, 'text_temperature':0.7,
                   'max_request_audio_seconds':60}
REMOTE_FIELDS = REMOTE_DEFAULTS.keys() | {'api_key_env'}


MOSS_GENERATION_FIELDS = {'max_new_tokens', 'temperature', 'top_p', 'top_k'}


def validate_moss_generation(settings):
    if not isinstance(settings, dict) or settings.keys() != MOSS_GENERATION_FIELDS:
        raise ValueError(f'MOSS generation must specify {", ".join(sorted(MOSS_GENERATION_FIELDS))}')
    for key, minimum in [('max_new_tokens', 1), ('top_k', 0)]:
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f'MOSS {key} must be an integer >= {minimum}')
    for key in ('temperature', 'top_p'):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'MOSS {key} must be positive and finite')
    if settings['top_p'] > 1:
        raise ValueError('MOSS top_p must be <= 1')


def resolve_qwen(config: dict) -> dict:
    """Public input is the nested qwen section; returned settings are internal only."""
    if not isinstance(config,dict):
        raise ValueError('qwen configuration must be an object')
    unknown = config.keys() - (COMMON_DEFAULTS.keys() | {'provider', 'remote', 'worker_log'})
    if unknown:
        raise ValueError(f'Unknown configuration qwen.{sorted(unknown)[0]}')
    if config.get('provider', 'remote') != 'remote':
        raise ValueError('qwen.provider must be remote for the deployed Qwen service')
    backend = config.get('remote', {})
    if not isinstance(backend, dict):
        raise ValueError('qwen.remote must be an object')
    unknown = backend.keys() - REMOTE_FIELDS
    if unknown:
        raise ValueError(f'Unknown configuration qwen.remote.{sorted(unknown)[0]}')
    if 'api_key_env' in backend:
        name = backend['api_key_env']
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
            raise ValueError('qwen.remote.api_key_env must be an environment variable name')
    cfg = {**COMMON_DEFAULTS, **config, **REMOTE_DEFAULTS, **backend, 'provider': 'remote'}
    cfg.pop('remote', None)
    for field in ('window_seconds','total_timeout_seconds','timeout_seconds'):
        value=cfg[field]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError(f'qwen {field} must be positive and finite')
    for field in ('temperature', 'text_temperature'):
        value = cfg[field]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 2:
            raise ValueError(f'qwen.remote.{field} must be between 0 and 2')
    value=cfg['max_request_audio_seconds']
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=1:
        raise ValueError('qwen.remote.max_request_audio_seconds must be finite and greater than 1')
    for field,minimum in [('max_tokens',1),('max_inline_bytes',4096)]:
        if isinstance(cfg[field],bool) or not isinstance(cfg[field],int) or cfg[field]<minimum:
            raise ValueError(f'qwen {field} must be an integer >= {minimum}')
    if not isinstance(cfg['model'],str) or not cfg['model'].strip():
        raise ValueError('Qwen model must be nonempty')
    try:
        url=urlsplit(cfg['base_url']);port=url.port
        valid=url.scheme in {'http','https'} and url.hostname and not (url.username or url.password or url.query or url.fragment) and port!=0
    except (ValueError,TypeError):
        valid=False
    if not valid:
        raise ValueError('Qwen base_url must be an HTTP(S) URL without embedded credentials, query or fragment')
    return cfg


def qwen_identity(config: dict) -> dict:
    selected=resolve_qwen(config)
    return {key:selected[key] for key in ('provider','base_url','model')}
