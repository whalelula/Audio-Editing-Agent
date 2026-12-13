"""Resolve one Qwen backend per task; inactive credentials cannot affect routing."""
from __future__ import annotations
import copy
import math
from urllib.parse import urlsplit

COMMON_DEFAULTS = {'window_seconds': 60, 'max_inline_bytes': 7000000, 'total_timeout_seconds': 600}
BACKENDS = {
    'remote': {
        'base_url': 'http://127.0.0.1:18001/v1',
        'model': 'Qwen3Omni-Instruct',
        'timeout_seconds': 300,
        'max_tokens': 4096,
        'temperature': 0.0,
        'text_temperature': 0.0,
        'max_request_audio_seconds': 60,
    },
    'cloud': {
        'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'model': 'qwen3.8-omni-flash',
        'api_key_env': 'DASHSCOPE_API_KEY',
        'timeout_seconds': 120,
        'max_tokens': 4096,
        'max_retries': 2,
        'audio_content_type': 'input_audio',
    },
}
REMOTE_FIELDS = {
    'base_url', 'model', 'api_key_env', 'api_key_file', 'timeout_seconds',
    'max_tokens', 'temperature', 'text_temperature', 'max_request_audio_seconds',
}
CONNECTION_FIELDS = REMOTE_FIELDS | {'api_key', 'max_retries', 'audio_raw_b64', 'audio_content_type'}


def resolve_qwen(config: dict) -> dict:
    """Public input is the nested qwen section; returned settings are internal only."""
    if not isinstance(config, dict):
        raise ValueError('qwen configuration must be an object')
    obsolete = CONNECTION_FIELDS & config.keys()
    if obsolete:
        raise ValueError(f'Move flat qwen settings {sorted(obsolete)} into qwen.cloud or qwen.remote; set qwen.provider explicitly')
    provider = config.get('provider', 'remote')
    if provider not in BACKENDS:
        raise ValueError(f'Unknown qwen.provider: {provider}; choose remote or cloud')
    backend = config.get(provider, {})
    if not isinstance(backend, dict):
        raise ValueError(f'qwen.{provider} must be an object')
    if 'api_key' in backend:
        raise ValueError('Remove api_key; use api_key_env or api_key_file')
    cfg = copy.deepcopy(COMMON_DEFAULTS)
    cfg.update({k: v for k, v in config.items() if k not in {'provider', 'remote', 'cloud'}})
    cfg.update(copy.deepcopy(BACKENDS[provider]))
    cfg.update(copy.deepcopy(backend))
    cfg['provider'] = provider
    if provider == 'remote' and ({'max_retries', 'audio_raw_b64', 'audio_content_type'} & backend.keys()):
        raise ValueError('Remote Qwen uses no automatic network retries or cloud media options')
    for field in ('window_seconds', 'total_timeout_seconds', 'timeout_seconds'):
        value = cfg[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'qwen {field} must be positive and finite')
    if provider == 'remote':
        value = cfg['max_request_audio_seconds']
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 1:
            raise ValueError('qwen.remote.max_request_audio_seconds must be finite and greater than 1')
        for field in ('temperature', 'text_temperature'):
            tval = cfg[field]
            if isinstance(tval, bool) or not isinstance(tval, (int, float)) or not math.isfinite(tval) or not 0 <= tval <= 2:
                raise ValueError(f'qwen.remote.{field} must be finite and between 0 and 2')
        if 'api_key_env' in cfg and cfg['api_key_env'] is not None:
            if not isinstance(cfg['api_key_env'], str) or not cfg['api_key_env'].strip():
                raise ValueError('qwen.remote.api_key_env must be nonempty')
    for field, minimum in [('max_tokens', 1), ('max_inline_bytes', 4096)]:
        if isinstance(cfg[field], bool) or not isinstance(cfg[field], int) or cfg[field] < minimum:
            raise ValueError(f'qwen {field} must be an integer >= {minimum}')
    if provider == 'cloud' and cfg['audio_content_type'] not in {'input_audio', 'audio_url'}:
        raise ValueError('qwen.cloud.audio_content_type must be input_audio or audio_url')
    if not isinstance(cfg['model'], str) or not cfg['model'].strip():
        raise ValueError('Qwen model must be nonempty')
    try:
        url = urlsplit(cfg['base_url'])
        port = url.port
        valid = url.scheme in {'http', 'https'} and url.hostname and not (url.username or url.password or url.query or url.fragment) and port != 0
    except (ValueError, TypeError):
        valid = False
    if not valid:
        raise ValueError('Qwen base_url must be an HTTP(S) URL without embedded credentials, query or fragment')
    return cfg


def qwen_identity(config: dict) -> dict:
    selected = resolve_qwen(config)
    return {key: selected[key] for key in ('provider', 'base_url', 'model')}


def siliconflow_audio_url(config: dict) -> bool:
    """Scope the verified uncapped inline route to SiliconFlow audio_url requests."""
    return (config.get('provider') == 'cloud'
            and config.get('audio_content_type') == 'audio_url'
            and urlsplit(config.get('base_url', '')).hostname == 'api.siliconflow.cn')
