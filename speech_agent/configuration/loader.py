"""Local configuration and explicit secret-file loading (no secret serialization)."""
from __future__ import annotations
import copy
import json
import os
import re
from pathlib import Path
from speech_agent.perception.config import resolve_qwen

V1=Path(__file__).resolve().parents[2]


def _merge(base,patch):
    for key,value in patch.items():
        if isinstance(value,dict) and isinstance(base.get(key),dict):
            _merge(base[key],value)
        else:
            base[key]=copy.deepcopy(value)
    return base


from .paths import PATH_FIELDS, _ConfigPath, _read_layer, resolve_required_paths


def validate_settings(config):
    from speech_agent.models.remote import service_url
    from speech_agent.models.registry import enabled_engines, on_demand_engines, MODELS, implementation
    enabled_engines(config)
    on_demand_engines(config)
    for engine in MODELS:
        service_url(config,engine)
    for variable in ('SPEECH_AGENT_ENV_ROOT', 'SPEECH_AGENT_NODE'):
        if variable in os.environ:
            raise ValueError(f'Remove obsolete {variable}; use scripts/setup_env.sh and its installation record')
    if '_installation' in config:
        raise ValueError('_installation is internal and cannot be supplied in configuration')
    from .schema import validate_shape, validate_types
    validate_shape(config)
    validate_types(config)
    resolve_qwen(config.get('qwen',{}))
    for name, spec in MODELS.items():
        if spec.validate:
            implementation(spec.validate)(config.get(name, {}))


def load_settings(path=None, *, required_engines=None):
    """User settings only; usable before environments have been installed."""
    from .schema import validate_shape
    from speech_agent.models.registry import MODELS
    config = {name: copy.deepcopy(dict(spec.defaults)) for name, spec in MODELS.items()}
    for values in config.values():
        for key, value in values.items():
            if key in PATH_FIELDS and isinstance(value, str):
                values[key] = _ConfigPath(value, V1/'config')
    _merge(config, _read_layer(V1/'config/default.json',resolve_paths=False))
    validate_shape(config)
    for section,variables in {'deepseek':{'base_url':'DEEPSEEK_BASE_URL','model':'DEEPSEEK_MODEL'},
                              'dsh':{'base_url':'DSH_BASE_URL','model':'DSH_MODEL','api_key_env':'DSH_API_KEY_ENV'}}.items():
        for field,variable in variables.items():
            if os.environ.get(variable):config.setdefault(section,{})[field]=os.environ[variable]
    if os.environ.get('DSH_MAX_TOKENS'):
        try: config.setdefault('dsh',{})['max_tokens']=int(os.environ['DSH_MAX_TOKENS'])
        except ValueError as exc: raise ValueError('DSH_MAX_TOKENS must be an integer') from exc
    for field,variable in {'base_url':'DASHSCOPE_BASE_URL','model':'QWEN_MM_API_OMNI_MODEL'}.items():
        if os.environ.get(variable):
            config.setdefault('qwen',{}).setdefault('cloud',{})[field]=os.environ[variable]
    local=V1/'config/local.json'
    for layer in ([local] if local.is_file() else [])+([path] if path else []):
        patch=_read_layer(layer,resolve_paths=False)
        validate_shape(patch)
        _merge(config,patch)
    validate_settings(config)
    if required_engines is None:
        from speech_agent.execution.catalogue import required_engines as select_engines
        required_engines=select_engines(config)
    resolve_required_paths(config,required_engines)
    return config


def load_config(path=None):
    from speech_agent.installation import select_runtime, read_installation
    # Bootstrap only. The command resolves the models it actually uses later.
    config = load_settings(path, required_engines=())
    runtime = select_runtime(None, config, V1)
    facts = read_installation(runtime, V1)
    from speech_agent.models.registry import get_model
    for engine, installed in facts['engines'].items():
        spec = get_model(engine)
        cfg = config.setdefault(engine, {})
        configured_python=cfg.get('python')
        if (configured_python and not re.search(r'\$(?:\w+|\{[^}]+\})',configured_python)
                and Path(configured_python).resolve()!=Path(installed['python']).resolve()):
            raise ValueError(f'{engine}.python changed; run scripts/setup_env.sh to validate the new environment')
        if not cfg.get('python'):
            cfg['python']=installed['python']
        cfg['repo']=installed['repo']
        for key, relative in spec.installed_defaults.items():
            if not cfg.get(key):
                cfg[key] = installed.get(key, str(runtime/relative))
    config.setdefault('dsh', {})['runtime_dir'] = str(runtime)
    config.setdefault('dsp', {})['ffmpeg_path'] = facts['tools']['ffmpeg_path']
    sheetsage_config = config.get('sheetsage2', {})
    if sheetsage_config.get('ffmpeg') == 'ffmpeg':
        sheetsage = facts.get('engines', {}).get('sheetsage2', {})
        environment_ffmpeg = (Path(sheetsage['python']).parent/'ffmpeg'
                              if sheetsage.get('python') else None)
        sheetsage_config['ffmpeg'] = str(environment_ffmpeg) if (
            environment_ffmpeg is not None and environment_ffmpeg.is_file()
        ) else facts['tools']['ffmpeg_path']
    config['_installation'] = facts
    return config


def load_credentials(config):
    result={}
    for name,default in (('deepseek','DEEPSEEK_API_KEY'),('dsh','DEEPSEEK_API_KEY'),('qwen','DASHSCOPE_API_KEY')):
        if name not in config:
            continue
        section=resolve_qwen(config[name]) if name=='qwen' else config[name]
        if name=='qwen' and section['provider']=='remote' and not section.get('api_key_env') and not section.get('api_key_file'):
            continue
        variable=section.get('api_key_env',default)
        if not os.environ.get(variable) and section.get('api_key_file'):
            expanded=os.path.expandvars(section['api_key_file'])
            if re.search(r'\$(?:\w+|\{[^}]+\})',expanded):
                raise ValueError(f'Unresolved {name} credential path environment variable: {expanded}')
            path=Path(expanded).expanduser()
            path=getattr(section['api_key_file'],'base',Path.cwd())/path
            if path.is_file():
                value=path.read_text().strip()
                if not value or any(char.isspace() for char in value):
                    raise ValueError(f'{name} api_key_file must contain one raw token')
                os.environ[variable]=value
        result[name]=bool(os.environ.get(variable))
    if config.get('deepseek',{}).get('base_url'):
        os.environ['DEEPSEEK_BASE_URL']=config['deepseek']['base_url']
    return result


def safe_config(config):
    def redact(value):
        if isinstance(value,dict):
            return {k:('[REDACTED]' if k.lower() in ('api_key','token','password','secret') else redact(v)) for k,v in value.items()}
        if isinstance(value,list):return [redact(v) for v in value]
        return value
    return redact(config)
