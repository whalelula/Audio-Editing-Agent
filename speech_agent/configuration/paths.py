"""File-relative settings paths and selected-model requirements."""
from __future__ import annotations
import json
import os
import re
from pathlib import Path

V1 = Path(__file__).resolve().parents[2]

PATH_FIELDS = {'python','config','checkpoint','qwen_path','t5_path',
               'judge_checkpoint','span_checkpoint','clap_checkpoint','hf_cache','api_key_file','runtime_dir',
               'checkpoint_root','worker_log','state_dir','sessions_dir','pe_config',
               'system_file','tools_file','persona_file','model_path','vae_path','base_model_path'}


class _ConfigPath(str):
    """A not-yet-resolved path retains its defining file across configuration merges."""
    def __new__(cls, value, base):
        result = super().__new__(cls, value)
        result.base = Path(base)
        return result

    def __reduce__(self):
        return type(self), (str(self), self.base)


def _read_layer(path, *, resolve_paths=True):
    path=Path(path).expanduser().resolve()
    def remember(value, location=()):
        if not isinstance(value,dict):
            return value
        result={}
        for key,item in value.items():
            if key in PATH_FIELDS and isinstance(item, str) and item:
                result[key]=_ConfigPath(item, path.parent)
            elif location == ('skills',) and key == 'directories' and isinstance(item, list):
                result[key]=[_ConfigPath(v, path.parent) if isinstance(v, str) else v for v in item]
            else:
                result[key]=remember(item, location+(key,))
        return result
    result=remember(json.loads(path.read_text()))
    if resolve_paths:
        from speech_agent.models.registry import model_names
        resolve_required_paths(result, model_names())
    return result


def resolve_required_paths(config, engines=()):
    """Resolve final values; inactive model placeholders remain available for later use."""
    from speech_agent.models.registry import model_names
    engines=set(engines)
    if '_installation' in config:
        missing = engines - config['_installation'].get('engines', {}).keys()
        if missing:
            name = sorted(missing)[0]
            raise ValueError(f'{name} is not installed; run scripts/setup_env.sh --models {name}')
    def resolve(value, location=()):
        if isinstance(value, dict):
            for key, item in list(value.items()):
                value[key]=resolve(item, location+(key,))
            return value
        if isinstance(value, list):
            return [resolve(item, location) for item in value]
        key=location[-1] if location else ''
        if not value or not isinstance(value, str) or (key not in PATH_FIELDS and location!=('skills','directories')):
            return value
        expanded=os.path.expandvars(value)
        if re.search(r'\$(?:\w+|\{[^}]+\})',expanded):
            optional=(key=='api_key_file' or location[0] in model_names() and location[0] not in engines
                      or location[0] in {'plugins','skills'} or key=='persona_file')
            if optional:
                return value
            raise ValueError(f'Unresolved path environment variable in {".".join(location)}: {value}')
        target=Path(expanded).expanduser()
        base=getattr(value,'base',V1/'config')
        return str((base/target).resolve())
    resolve(config)
    facts=config.get('_installation',{}).get('engines',{})
    for name in engines:
        python=config.get(name,{}).get('python')
        if name in facts and python and Path(python).resolve()!=Path(facts[name]['python']).resolve():
            raise ValueError(f'{name}.python changed; run scripts/setup_env.sh to validate the new environment')
    return config
