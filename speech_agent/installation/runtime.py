"""Runtime requirements shared by entry points and session execution."""
from __future__ import annotations
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from speech_agent.configuration.loader import V1, load_credentials
from speech_agent.models.errors import redact_secrets
from speech_agent.perception.config import qwen_identity
from speech_agent.perception.transport import check_qwen_connection
from speech_agent.models.registry import enabled_engines, get_model


def check_model_services(config):
    from speech_agent.models.remote import check_service
    from speech_agent.execution.catalogue import required_engines
    from speech_agent.configuration.loader import resolve_required_paths
    resolve_required_paths(config, required_engines(config))
    return {engine:check_service(config,engine) for engine in required_engines(config)}


def task_runtime_config(config):
    """Task preflight follows exposed capabilities, not every configured service."""
    from speech_agent.execution.catalogue import required_engines, require_task_tools
    from speech_agent.configuration.loader import resolve_required_paths
    require_task_tools(config)
    engines = required_engines(config)
    resolve_required_paths(config, engines)
    return {**config, 'model_services': {**config.get('model_services', {}), 'enabled': list(engines)}}


def python_environment(config):
    from .checks import sources_lock
    expected_version = tuple(map(int, sources_lock()['python']['main'].split('.')))
    prefix=Path(sys.prefix).resolve()
    expected=Path(config['_installation']['main_python']).parent.parent.resolve()
    return {'name':prefix.name,'prefix':str(prefix),'executable':sys.executable,
            'version':sys.version.split()[0],
            'ok':prefix==expected and (prefix/'conda-meta').is_dir()
                 and sys.version_info[:3]==expected_version}


def verify_runtime(config):
    from speech_agent.configuration.loader import resolve_required_paths
    resolve_required_paths(config, enabled_engines(config))
    if '_installation' not in config:
        raise ValueError('Missing installation; run scripts/setup_env.sh')
    if not python_environment(config)['ok']:
        raise ValueError('Python does not match selected installation; use ./run')
    from .checks import check_checkout,sources_lock
    facts=config['_installation']; lock=sources_lock()
    from speech_agent.models.artifacts import remote_mode
    for name in (() if remote_mode(config) else enabled_engines(config)):
        check_checkout(facts['engines'][name]['repo'],lock['sources'][get_model(name).installation.source])
    from .dsh import verify_published_runtime
    verify_published_runtime(facts['dsh'])
    node=subprocess.check_output([facts['tools']['node_path'],'--version'],text=True).strip()
    if node!='v'+lock['node']['version']:
        raise ValueError('Installed Node version differs from source lock; run scripts/setup_env.sh')
    ffmpeg=subprocess.check_output([facts['tools']['ffmpeg_path'],'-version'],text=True)
    if not ffmpeg.startswith('ffmpeg version '+lock['ffmpeg']['version']):
        raise ValueError('Installed FFmpeg version differs from source lock; run scripts/setup_env.sh')


def environment_record(config):
    record={'python':sys.version, 'python_environment':python_environment(config), 'packages':{}, 'engines':{},
            'qwen':qwen_identity(config.get('qwen',{}))}
    for package in ('numpy','scipy','soundfile','fastapi','pydantic'):
        record['packages'][package]=importlib.metadata.version(package)
    for name in enabled_engines(config):
        from speech_agent.models.artifacts import remote_mode
        if remote_mode(config):
            from speech_agent.models.remote import check_service
            status = check_service(config, name)
            record['engines'][name] = {'remote': True, 'instance_id': status['instance_id'],
                                       'contract': status['contract']}
            continue
        from .provenance import model_provenance
        record['engines'][name]={**model_provenance(name, config[name]),
                                 'checkpoint':config[name].get('checkpoint')}
    record['dsh']=dict(config['_installation']['dsh'])
    version=subprocess.run([config['dsp']['ffmpeg_path'],'-version'],capture_output=True,text=True)
    record['ffmpeg']=version.stdout.splitlines()[0] if version.returncode==0 else 'unavailable'
    return record


def preflight(config):
    missing = [name for name, available in load_credentials({'dsh':config.get('dsh',{})}).items() if not available]
    if missing:
        raise ValueError('Missing API credentials: ' + ', '.join(missing))
    verify_runtime(task_runtime_config(config))
    check_model_services(config)




def doctor(config):
    from speech_agent.execution.catalogue import selected_tools, required_engines
    tools = set(selected_tools(config))
    qwen_needed = bool(tools & {'omni_listen', 'omni_transcribe', 'omni_review',
                               'AuK-edit-tool', 'AuK-generate-tool'})
    credential_config = {'dsh': config.get('dsh', {})}
    from speech_agent.models.artifacts import remote_mode
    if not remote_mode(config) and set(required_engines(config)) & {'auk', 'stable_audio', 'ace_step'}:
        credential_config['deepseek'] = config.get('deepseek', {})
    credentials=load_credentials(credential_config)
    checks=[]
    def check(name,ok,detail): checks.append({'name':name,'ok':bool(ok),'detail':str(detail)})
    runtime=python_environment(config)
    from speech_agent.models.remote import check_service
    for engine in enabled_engines(config):
        try:
            status=check_service(config,engine)
            check(f'{engine}.service',True,json.dumps(status,ensure_ascii=False))
        except Exception as exc:
            check(f'{engine}.service',False,exc)
    check('python.environment',runtime['ok'],json.dumps(runtime,ensure_ascii=False))
    from speech_agent.installation.preflight import asset_checks, engine_checks
    checks.extend(asset_checks(config))
    checks.extend(engine_checks(config))
    ffmpeg=config.get('dsp',{}).get('ffmpeg_path')
    check('ffmpeg',ffmpeg and Path(ffmpeg).is_file(),ffmpeg or 'Run scripts/setup_env.sh')
    if ffmpeg and Path(ffmpeg).is_file():
        filters=subprocess.run([ffmpeg,'-hide_banner','-filters'],capture_output=True,text=True)
        check('rubberband',filters.returncode==0 and 'rubberband' in filters.stdout,'independent tempo/pitch DSP')
    try:
        verify_runtime(config)
        check('installation.runtime',True,'Recorded interpreter, pinned sources and tools verified')
        from .checks import check_packages,check_conda
        check_packages(config['_installation']['main_python'],V1/'dependencies/requirements.lock')
        check_conda(Path(config['_installation']['main_python']).parent.parent,V1/'dependencies/environments/main.conda.lock')
        check('python.dependencies',True,'Locked packages verified')
        facts=config['_installation']['dsh']
        check('dsh.dependencies',Path(facts['cli_path']).is_file(),
              f"Official compiled {facts['package_name']} {facts['version']}")
    except Exception as exc:
        check('installation.runtime',False,exc)
    for package in ('numpy','soundfile','fastapi','jsonschema'):
        try: version=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: version=None
        check(package,version,version or 'not installed')
    for name,present in credentials.items():check(f'{name}.credentials',present,'configured' if present else 'missing')
    if qwen_needed:
        try:
            details=check_qwen_connection(config.get('qwen',{}))
            check('qwen.remote',True,json.dumps(details))
        except Exception as exc:
            check('qwen.remote',False,redact_secrets(str(exc),config))
    return {'ready':all(item['ok'] for item in checks),'checks':checks}
