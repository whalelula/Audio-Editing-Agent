"""Standard-library installation selection shared by setup and every entrypoint."""
from __future__ import annotations
import json
import os
import uuid
from pathlib import Path
from speech_agent.models.registry import get_model


def read_record(path):
    try:
        value = json.loads(Path(path).read_text())
        if not isinstance(value, dict):
            raise ValueError('Expected an object')
        return value
    except (OSError, ValueError) as exc:
        raise ValueError(f'Invalid or missing installation record: {path}; run scripts/setup_env.sh') from exc


def select_runtime(explicit, config, root):
    configured = config.get('dsh', {}).get('runtime_dir')
    if explicit and configured and Path(explicit).expanduser().resolve() != Path(configured).resolve():
        raise ValueError('--runtime and dsh.runtime_dir conflict; choose one consistent runtime')
    if explicit or configured:
        return Path(explicit or configured).expanduser().resolve()
    pointer = Path(root) / '.runtime/runtime-path'
    recorded = pointer.read_text().strip() if pointer.is_file() else None
    if recorded is not None and (not recorded or not Path(recorded).is_absolute()):
        raise ValueError('Invalid runtime-path; run scripts/setup_env.sh with --runtime')
    return Path(recorded or Path(root) / '.runtime').expanduser().resolve()


def select_env_root(explicit, runtime, root, conda_base):
    if explicit:
        return Path(explicit).expanduser().resolve()
    path = Path(runtime) / 'installation.json'
    if path.is_file():
        facts = read_record(path)
        if facts.get('project_root') == str(Path(root).resolve()):
            value = facts.get('env_root')
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ValueError('Invalid installed env_root; specify --env-root')
            return Path(value)
    return Path(conda_base).resolve() / 'envs'


def read_installation(runtime, root):
    facts = read_record(Path(runtime) / 'installation.json')
    try:
        if facts.get('installation_version') != 1:
            raise ValueError('Installation record must be regenerated')
        if facts['project_root'] != str(Path(root).resolve()):
            raise ValueError('Installation belongs to another project location')
        paths = [facts['main_python'], facts['env_root'], facts['tools']['node_path'],
                 facts['tools']['ffmpeg_path'], facts['dsh']['source_dir'], facts['dsh']['node_path'], facts['dsh']['cli_path']]
        for name in facts['engines']:
            paths += [facts['engines'][name]['python'], facts['engines'][name]['repo']]
        for name, installed in facts['engines'].items():
            for key in get_model(name).installed_defaults:
                if key in installed:
                    paths.append(installed[key])
        if any(not isinstance(p, str) or not Path(p).is_absolute() for p in paths):
            raise ValueError('Installation paths must be absolute')
        if facts['dsh']['node_path'] != facts['tools']['node_path']:
            raise ValueError('Conflicting Node installation records')
        lock = read_record(Path(root) / 'dependencies/sources.lock.json')
        for name in facts['engines']:
            installed = facts['engines'][name]
            if name == 'ace_step' and Path(installed['checkpoint_root']).resolve() != (Path(runtime)/'ace_step/checkpoints').resolve():
                raise ValueError('ACE-Step checkpoint_root must be inside the selected runtime at ace_step/checkpoints')
            weights = installed.get('weights')
            if weights is not None and weights != lock.get('weights', {}).get(get_model(name).installation.source):
                raise ValueError(f'{name} recorded weight revisions differ from dependency lock')
            source = installed['repo']
            expected = Path(runtime) / 'sources' / f'{name}-{lock["sources"][get_model(name).installation.source]["commit"]}'
            if Path(source).resolve() != expected.resolve():
                raise ValueError(f'{name} source is outside the selected pinned installation')
        spec=lock['sources']['dsh']
        dsh=facts['dsh']
        expected=Path(runtime)/'packages'/f'dsh-{spec["version"]}'
        if (Path(dsh['source_dir']).resolve()!=expected.resolve()
                or dsh['version']!=spec['version'] or dsh['package_name']!=spec['package']
                or dsh['revision']!=spec['commit']
                or Path(dsh['cli_path']).resolve()!=(expected/'node_modules'/spec['package']/'lib/bin.js').resolve()):
            raise ValueError('dsh published package is outside the selected pinned installation')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f'Invalid installation: {exc}; see docs/installation.md. '
            'Use scripts/setup_env.sh --runtime <new-directory>; '
            'if dsh.runtime_dir is explicitly configured, set it to the same new directory.'
        ) from exc
    return facts



def write_record(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(record,indent=2)+'\n')
    os.replace(temporary,path)
