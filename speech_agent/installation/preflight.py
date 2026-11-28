"""Read-only checks: paths, full weight sets, selected interpreters and GPU indices."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
from speech_agent.configuration.loader import V1
from speech_agent.models.registry import enabled_engines, get_model, implementation


def asset_checks(config):
    from speech_agent.models.artifacts import remote_mode
    if remote_mode(config):
        return []  # check_model_services verifies remote model health and provenance.
    checks = []
    for engine in enabled_engines(config):
        spec = get_model(engine)
        if spec.assets:
            checks.extend(implementation(spec.assets)(config.get(engine, {})))
    return checks


def engine_checks(config):
    from speech_agent.models.artifacts import remote_mode
    if remote_mode(config):
        return []
    checks=[]
    for engine in enabled_engines(config):
        cfg=config.get(engine,{})
        spec=get_model(engine).installation
        python=cfg.get('python');repo=cfg.get('repo')
        for name,value in [('python',python),('repo',repo)]:
            checks.append({'name':f'{engine}.{name}','ok':bool(value and Path(value).exists()),'detail':value or 'Run scripts/setup_env.sh'})
        if not python or not repo or not Path(python).is_file() or not Path(repo).is_dir():continue
        try:
            from .checks import check_packages,check_checkout,check_conda,sources_lock
            check_packages(python,V1/spec.packages)
            check_conda(Path(python).parent.parent,V1/spec.conda)
            check_checkout(repo,sources_lock()['sources'][spec.source])
            env={**os.environ,'PYTHONPATH':os.pathsep.join(str(Path(repo)/path) for path in spec.source_paths),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
            # Test imports and selection without allocating model weights.
            code='import importlib,json,torch; m=importlib.import_module('+repr(spec.module)+'); print(json.dumps({"module":m.__file__,"gpus":torch.cuda.device_count()}))'
            code='; '.join((*spec.imports, code))
            process=subprocess.run([python,'-c',code],cwd=repo,env=env,capture_output=True,text=True,timeout=90)
            if process.returncode:raise RuntimeError(process.stderr[-1500:])
            facts=json.loads(process.stdout.splitlines()[-1])
            if not Path(facts['module']).resolve().is_relative_to(Path(repo).resolve()):raise RuntimeError('Imported model from a different source checkout')
            for field in spec.devices:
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
