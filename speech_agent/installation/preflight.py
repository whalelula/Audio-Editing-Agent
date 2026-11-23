"""Read-only checks: paths, full weight sets, selected interpreters and GPU indices."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
from speech_agent.configuration.loader import V1
from speech_agent.models.registry import enabled_engines, get_model, implementation


def asset_checks(config):
    checks = []
    for engine in enabled_engines(config):
        spec = get_model(engine)
        if spec.assets:
            checks.extend(implementation(spec.assets)(config.get(engine, {})))
    return checks


def engine_checks(config, *, check_devices=True):
    checks=[]
    for engine in enabled_engines(config):
        cfg=config.get(engine,{})
        spec=get_model(engine).installation
        python=cfg.get('python');repo=cfg.get('repo')
        for name,value in [('python',python),('repo',repo)]:
            checks.append({'name':f'{engine}.{name}','ok':bool(value and Path(value).exists()),'detail':value or 'Run scripts/setup_env.sh'})
        if not python or not repo or not Path(python).is_file() or not Path(repo).is_dir():continue
        try:
            from .checks import check_packages,check_checkout,check_conda,check_pip_consistency,sources_lock
            check_packages(python,V1/spec.packages)
            check_pip_consistency(python, allow_moss_cudnn=engine=='moss_music')
            mode=(config.get('_installation') or {}).get('engines', {}).get(engine, {}).get('mode', 'managed')
            if mode=='managed':
                check_conda(Path(python).parent.parent,V1/spec.conda)
            check_checkout(repo,sources_lock()['sources'][spec.source])
            from speech_agent.models.environment import worker_environment
            env=worker_environment(config, engine)
            env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
            gpu_count='torch.cuda.device_count()' if check_devices else 'None'
            code=('import importlib,json,sys,torch; '
                  f'm=importlib.import_module({spec.module!r}); '
                  'print(json.dumps({"module":m.__file__,"prefix":sys.prefix,'
                  f'"gpus":{gpu_count}}}))')
            code='; '.join((*spec.imports, code))
            process=subprocess.run([python,'-c',code],cwd=repo,env=env,capture_output=True,text=True,timeout=90)
            if process.returncode:raise RuntimeError(process.stderr[-1500:])
            facts=json.loads(process.stdout.splitlines()[-1])
            module_path=Path(facts['module']).resolve()
            repo_path=Path(repo).resolve()
            if spec.module_origin not in {'source', 'environment'}:
                raise ValueError('Unknown model module_origin: '+spec.module_origin)
            expected_root=repo_path if spec.module_origin=='source' else Path(facts['prefix']).resolve()
            if not module_path.is_relative_to(expected_root):
                raise RuntimeError('Imported model from outside its expected '+spec.module_origin+' directory: '+str(module_path))
            for field in spec.devices if check_devices else ():
                device=cfg.get(field)
                valid=isinstance(device,str) and device.startswith('cuda:') and device[5:].isdigit() and int(device[5:])<facts['gpus']
                checks.append({'name':f'{engine}.{field}','ok':valid,'detail':f'{device or "not configured"}; {facts["gpus"]} visible GPUs'})
            checks.append({'name':f'{engine}.dependencies','ok':True,'detail':'Pinned required packages, public source and imports verified'})
        except Exception as exc:
            checks.append({'name':f'{engine}.dependencies','ok':False,'detail':str(exc)[-1800:]})
    for engine in enabled_engines(config):
        extra=get_model(engine).extra_checks
        if extra:
            checks.extend(implementation(extra)(config.get(engine, {})))
    return checks
