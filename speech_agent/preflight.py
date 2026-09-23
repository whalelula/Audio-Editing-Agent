"""Read-only checks: paths, full weight sets, selected interpreters and GPU indices."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
from .config import V1


def asset_checks(config):
    checks=[]
    def check(name,ok,detail):checks.append({'name':name,'ok':bool(ok),'detail':str(detail)})
    sam_fields=('checkpoint','t5_path','judge_checkpoint','clap_checkpoint')
    if config.get('sam',{}).get('predict_spans',True):sam_fields+=('span_checkpoint',)
    fields={'auk':('config','checkpoint','qwen_path'),'sam':sam_fields}
    for engine,required in fields.items():
        for field in required:
            value=config.get(engine,{}).get(field)
            path=Path(value) if value else None
            valid=path is not None and path.exists()
            if field=='clap_checkpoint':valid=path is not None and path.is_file()
            check(f'{engine}.{field}',valid,value or f'Set {engine}.{field} in config/local.json')
            if not valid:continue
            files=[]
            if engine=='auk' and field=='checkpoint':files=[path.parent/'vae.safetensors']
            if engine=='sam' and field in ('checkpoint','judge_checkpoint'):files=[path/'config.json',path/'checkpoint.pt']
            if field in ('qwen_path','t5_path','judge_checkpoint','span_checkpoint'):
                if field!='t5_path':files.append(path/'tokenizer_config.json')
                tokenizer=any((path/name).is_file() for name in ('tokenizer.json','spiece.model','vocab.json'))
                check(f'{engine}.{field}.tokenizer',tokenizer,f'Tokenizer files in {path}')
            if field in ('qwen_path','t5_path','span_checkpoint'):
                files.append(path/'config.json')
                if field in ('qwen_path','span_checkpoint'):files.append(path/'preprocessor_config.json')
                indexes=list(path.glob('*.index.json'))
                for index in indexes:
                    try:
                        mapping=json.loads(index.read_text()).get('weight_map',{})
                        if not isinstance(mapping,dict) or not mapping:
                            raise ValueError(f'Empty or invalid weight_map in {index}')
                        files.extend(path/part for part in set(mapping.values()))
                    except (ValueError,TypeError) as exc:check(f'{engine}.{field}.index',False,exc)
                if not indexes:
                    check(f'{engine}.{field}.weights',any(path.glob('*.safetensors')) or (path/'pytorch_model.bin').is_file(),f'Model weights in {path}')
            for file in files:check(f'{engine}.{field}.file',file.is_file(),file)
    return checks


def clap_cache_check(cfg):
    """Verify the exact upstream RoBERTa dependency offline in SAM's interpreter."""
    check={'name':'sam.clap.roberta_cache','ok':False,
           'detail':'Prepare complete roberta-base tokenizer/config/weights in sam.hf_cache; no files are downloaded'}
    python=cfg.get('python')
    if not python or not Path(python).is_file():
        check['detail']+='; run scripts/setup_env.sh to configure the SAM interpreter'
        return check
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
    if cfg.get('hf_cache'):
        env['HF_HUB_CACHE']=str(cfg['hf_cache'])
    code='''import json
from pathlib import Path
from transformers import RobertaTokenizer, RobertaConfig
from transformers.utils.hub import cached_file
RobertaTokenizer.from_pretrained("roberta-base", local_files_only=True)
RobertaConfig.from_pretrained("roberta-base", local_files_only=True)
def locate(name):
    return cached_file("roberta-base", name, local_files_only=True,
                       _raise_exceptions_for_missing_entries=False)
weights = locate("model.safetensors") or locate("pytorch_model.bin")
if not weights:
    index = locate("model.safetensors.index.json") or locate("pytorch_model.bin.index.json")
    if not index:
        raise FileNotFoundError("roberta-base model weights missing")
    mapping = json.loads(Path(index).read_text()).get("weight_map", {})
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("roberta-base weight index is empty or invalid")
    for filename in set(mapping.values()):
        if not locate(filename):
            raise FileNotFoundError("roberta-base missing shard: " + filename)
print("roberta-base tokenizer/config/weights available offline")
'''
    try:
        process=subprocess.run([python,'-c',code],env=env,capture_output=True,text=True,timeout=90)
        if process.returncode:raise RuntimeError(process.stderr[-1500:])
        check.update(ok=True,detail='roberta-base tokenizer/config/weights available offline in SAM environment')
    except Exception as exc:
        check['detail']+='; '+str(exc)[-1500:]
    return check


def engine_checks(config):
    checks=[]
    for engine in ('auk','sam'):
        cfg=config.get(engine,{})
        python=cfg.get('python');repo=cfg.get('repo')
        for name,value in [('python',python),('repo',repo)]:
            checks.append({'name':f'{engine}.{name}','ok':bool(value and Path(value).exists()),'detail':value or 'Run scripts/setup_env.sh'})
        if not python or not repo or not Path(python).is_file() or not Path(repo).is_dir():continue
        try:
            sys.path.insert(0,str(V1/'scripts'))
            from install_runtime import check_packages,check_checkout,check_conda,sources_lock
            check_packages(python,V1/f'environments/{engine}.lock')
            check_conda(Path(python).parent.parent,V1/f'environments/{engine}.conda.lock')
            check_checkout(repo,sources_lock()['sources'][engine])
            env={**os.environ,'PYTHONPATH':os.pathsep.join([str(Path(repo)/'src'),repo]),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
            # Test imports and selection without allocating model weights.
            module='auk.infer.infer_auk' if engine=='auk' else 'sam_audio'
            code='import importlib,json,torch; m=importlib.import_module('+repr(module)+'); print(json.dumps({"module":m.__file__,"gpus":torch.cuda.device_count()}))'
            if engine=='sam':code='from torchcodec.decoders import AudioDecoder; '+code
            process=subprocess.run([python,'-c',code],cwd=repo,env=env,capture_output=True,text=True,timeout=90)
            if process.returncode:raise RuntimeError(process.stderr[-1500:])
            facts=json.loads(process.stdout.splitlines()[-1])
            if not Path(facts['module']).resolve().is_relative_to(Path(repo).resolve()):raise RuntimeError('Imported model from a different source checkout')
            for field in ('device','judge_device') if engine=='sam' else ('device',):
                device=cfg.get(field)
                valid=isinstance(device,str) and device.startswith('cuda:') and device[5:].isdigit() and int(device[5:])<facts['gpus']
                checks.append({'name':f'{engine}.{field}','ok':valid,'detail':f'{device or "not configured"}; {facts["gpus"]} visible GPUs'})
            checks.append({'name':f'{engine}.dependencies','ok':True,'detail':'Pinned required packages, public source and imports verified'})
        except Exception as exc:
            checks.append({'name':f'{engine}.dependencies','ok':False,'detail':str(exc)[-1800:]})
    checks.append(clap_cache_check(config.get('sam',{})))
    return checks
