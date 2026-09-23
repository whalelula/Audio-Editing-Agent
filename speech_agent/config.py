"""Local configuration and explicit secret-file loading (no secret serialization)."""
from __future__ import annotations
import copy
import json
import os
import re
from pathlib import Path
from .qwen_config import resolve_qwen

V1=Path(__file__).resolve().parents[1]


def _merge(base,patch):
    for key,value in patch.items():
        if isinstance(value,dict) and isinstance(base.get(key),dict):
            _merge(base[key],value)
        else:
            base[key]=copy.deepcopy(value)
    return base


PATH_FIELDS = {'python','config','checkpoint','qwen_path','t5_path',
               'judge_checkpoint','span_checkpoint','clap_checkpoint','hf_cache','api_key_file','runtime_dir',
               'worker_log','worker_log_dir'}


def _read_layer(path):
    path=Path(path).expanduser().resolve()
    def resolve(value):
        if not isinstance(value,dict):
            return value
        result={}
        for key,item in value.items():
            if key in PATH_FIELDS and item:
                expanded=os.path.expandvars(str(item))
                if key != 'api_key_file' and re.search(r'\$(?:\w+|\{[^}]+\})',expanded):
                    raise ValueError(f'Unresolved path environment variable: {item}')
                target=Path(expanded).expanduser()
                result[key]=str((path.parent/target).resolve())
            else:
                result[key]=resolve(item)
        return result
    return resolve(json.loads(path.read_text()))


REMOVED_FIELDS = {
    'auk': {'repo'}, 'sam': {'repo'},
    'dsh': {'source_dir', 'node_path', 'model'}, 'dsp': {'ffmpeg_path'},
    'deepseek': {'api_key'}, 'qwen': {'api_key'},
}


def validate_settings(config):
    for variable in ('SPEECH_AGENT_ENV_ROOT', 'SPEECH_AGENT_NODE'):
        if variable in os.environ:
            raise ValueError(f'Remove obsolete {variable}; use scripts/setup_env.sh and its installation record')
    for section, fields in REMOVED_FIELDS.items():
        for field in fields:
            if field in config.get(section, {}):
                raise ValueError(f'Remove obsolete configuration {section}.{field}; use the unified installation/configuration')
    if '_installation' in config:
        raise ValueError('_installation is internal and cannot be supplied in configuration')
    resolve_qwen(config.get('qwen',{}))
    sam=config.get('sam',{})
    if not isinstance(sam.get('predict_spans',True),bool):
        raise ValueError('sam.predict_spans must be a boolean')
    candidates=sam.get('reranking_candidates',8)
    if isinstance(candidates,bool) or not isinstance(candidates,int) or candidates<1:
        raise ValueError('sam.reranking_candidates must be an integer >= 1')


def load_settings(path=None):
    """User settings only; usable before environments have been installed."""
    config=_read_layer(V1/'config/default.json')
    for section,variables in {'deepseek':{'base_url':'DEEPSEEK_BASE_URL','model':'DEEPSEEK_MODEL'}}.items():
        for field,variable in variables.items():
            if os.environ.get(variable):config.setdefault(section,{})[field]=os.environ[variable]
    for field,variable in {'base_url':'DASHSCOPE_BASE_URL','model':'QWEN_MM_API_OMNI_MODEL'}.items():
        if os.environ.get(variable):
            config.setdefault('qwen',{}).setdefault('cloud',{})[field]=os.environ[variable]
    local=V1/'config/local.json'
    if local.is_file():_merge(config,_read_layer(local))
    if path:_merge(config,_read_layer(path))
    validate_settings(config)
    return config


def load_config(path=None):
    from .installation import select_runtime, read_installation
    config = load_settings(path)
    runtime = select_runtime(None, config, V1)
    facts = read_installation(runtime, V1)
    for engine in ('auk', 'sam'):
        cfg = config.setdefault(engine, {})
        installed = facts['engines'][engine]
        if cfg.get('python') and Path(cfg['python']).resolve() != Path(installed['python']).resolve():
            raise ValueError(f'{engine}.python changed; run scripts/setup_env.sh to validate the new environment')
        cfg.update(python=installed['python'], repo=installed['repo'])
    config.setdefault('dsh', {})['runtime_dir'] = str(runtime)
    config.setdefault('dsp', {})['ffmpeg_path'] = facts['tools']['ffmpeg_path']
    config['_installation'] = facts
    return config


def load_credentials(config):
    result={}
    for name,default in (('deepseek','DEEPSEEK_API_KEY'),('qwen','DASHSCOPE_API_KEY')):
        if name not in config:
            continue
        section=resolve_qwen(config[name]) if name=='qwen' else config[name]
        if name=='qwen' and section['provider']=='remote':
            continue
        variable=section.get('api_key_env',default)
        if not os.environ.get(variable) and section.get('api_key_file'):
            expanded=os.path.expandvars(section['api_key_file'])
            if re.search(r'\$(?:\w+|\{[^}]+\})',expanded):
                raise ValueError(f'Unresolved {name} credential path environment variable: {expanded}')
            path=Path(expanded).expanduser()
            if path.is_file():
                value=path.read_text().strip()
                if not value or any(char.isspace() for char in value):
                    raise ValueError(f'{name} api_key_file must contain one raw token')
                os.environ[variable]=value
        # dsh's dedicated profile expects the standard environment variable.
        if os.environ.get(variable):
            os.environ[default]=os.environ[variable]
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
