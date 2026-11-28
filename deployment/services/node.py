"""One supervisor per Azure node; no automatic restarts or Agent process ownership."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid


def node_index(env, count):
    if 'RANK' not in env or 'WORLD_SIZE' not in env:
        if count==1:return 0
        raise ValueError('Global RANK and WORLD_SIZE are required for a multi-node service deployment')
    rank,world=int(env['RANK']),int(env['WORLD_SIZE'])
    if world!=count or not 0<=rank<count:
        raise ValueError('Expected exactly one process per configured node')
    return rank


def validate_layout(nodes, gpus_per_node):
    expected={'qwen':2,'sam':1,'auk':1,'stable_audio':1,'ace_step':1}
    seen=set()
    for node in nodes:
        assigned=set()
        for name,gpus in node['services'].items():
            if name not in expected or name in seen or (len(gpus)<1 if name=='sam' else len(gpus)!=expected[name]):
                raise ValueError('Invalid or duplicate model GPU assignment: '+name)
            if any(not isinstance(g,int) or not 0<=g<gpus_per_node for g in gpus) or len(set(gpus))!=len(gpus) or assigned.intersection(gpus):
                raise ValueError('Model GPU assignments must be exclusive and within this node')
            assigned.update(gpus);seen.add(name)
    if seen!=set(expected):raise ValueError('Every selected model must be assigned exactly once')


def model_root(cfg):
    return str(PurePosixPath(cfg['model_mount_path'])/cfg['model_blob_prefix'])


def prepare_node_paths(cfg, rank, config_path):
    workdir=config_path.parent.resolve()
    base=(workdir/Path(cfg['runtime_root'])).resolve()
    persistent=Path(cfg['persistent_root']).resolve()
    root=(base/cfg['deployment_id']/('node-'+str(rank))).resolve()
    collected=[(workdir/name).resolve() for name in ('outputs','logs','user_logs','azureml-logs')]+[persistent]
    if (base==workdir or not base.is_relative_to(workdir) or not root.is_relative_to(base)
            or any(base.is_relative_to(path) or path.is_relative_to(base) for path in collected)):
        raise ValueError('Private runtime must be inside the job workspace and outside artifact collection paths')
    paths=dict(root=root,controls=root/'controls',cache=root/'cache',huggingface=root/'cache/huggingface',
               temp=root/'tmp',output=root/'output',secrets=root/'.secrets',
               logs=persistent/'logs'/('node-'+str(rank)),artifacts=persistent/'artifacts')
    target=root
    checks={}
    try:
        target=base; base.mkdir(parents=True,exist_ok=True,mode=0o700)
        target=root
        root.mkdir(parents=True,exist_ok=False,mode=0o700)
        for target in list(paths.values())[1:]:target.mkdir(parents=True,exist_ok=True,mode=0o700)
        for name,target in [('runtime',root),('persistent_logs',paths['logs']),('persistent_artifacts',paths['artifacts'])]:
            with tempfile.TemporaryFile(dir=target) as probe:
                probe.write(b'write-check');probe.flush();probe.seek(0)
                assert probe.read()==b'write-check'
            checks[name]=True
    except OSError as exc:
        raise type(exc)(exc.errno,f'Startup directory is not writable: {target} (uid={os.getuid()}, gid={os.getgid()}): {exc.strerror}') from exc
    from speech_agent.models.lifecycle import private_json
    private_json(paths['logs']/'startup-paths.json',dict(uid=os.getuid(),gid=os.getgid(),
        config_directory=str(config_path.parent),paths={k:str(v) for k,v in paths.items()},write_checks=checks,
        directory_metadata={k:dict(uid=v.stat().st_uid,gid=v.stat().st_gid,mode=oct(v.stat().st_mode&0o7777)) for k,v in paths.items()}))
    return paths


def qwen_command(cfg, environment):
    q=cfg['qwen']
    return [environment['python'],'-m','vllm.entrypoints.openai.api_server',
        '--host','127.0.0.1','--port',str(q['port']),'--model',str(PurePosixPath(model_root(cfg))/q['model_subdirectory']),
        '--served-model-name',q['served_model_name'],'--tensor-parallel-size','2',
        '--max-model-len',str(q['max_model_len']),'--max-num-seqs',str(q['max_num_seqs']),
        '--gpu-memory-utilization',str(q['gpu_memory_utilization']),'--dtype',q['dtype'],
        '--limit-mm-per-prompt',json.dumps({'audio':q['max_audios_per_request']}),
        '--disable-log-requests']


def qwen_runtime_environment(cfg, environment, root):
    relative=Path(cfg['qwen']['ipc_directory'])
    # vLLM appends a UUID to this address; Linux AF_UNIX permits 107 bytes.
    if (relative.is_absolute() or '..' in relative.parts or not relative.parts
            or len(os.fsencode(str(relative)))+1+36>107):
        raise ValueError('Qwen IPC directory must be a short private relative path')
    target=root/relative
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Qwen IPC directory escapes the private runtime')
    target.mkdir(parents=True,exist_ok=True,mode=0o700)
    if target.stat().st_uid!=os.getuid() or target.stat().st_mode&0o777!=0o700:
        raise ValueError('Qwen IPC directory must be private to the service user')
    return dict(environment,VLLM_RPC_BASE_PATH=str(relative))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();config_path=args.config.resolve();cfg=json.loads(config_path.read_text())
    lifetime=cfg.get('max_runtime_seconds')
    if not cfg.get('resource_selection_confirmed') or not (
            isinstance(lifetime,int) and lifetime>0 or lifetime is None and cfg.get('stop_policy')=='manual'):
        raise ValueError('Explicit resource selection and an authorized lifetime policy are required')
    validate_layout(cfg['nodes'],cfg['gpus_per_node'])
    rank=node_index(os.environ,len(cfg['nodes']))
    paths=prepare_node_paths(cfg,rank,config_path)
    if 'sam' in cfg['nodes'][rank]['services']:
        assets=cfg['sam_tokenizer_cache']
        cache=paths['cache']/assets['runtime_subdirectory']
        shutil.copytree(Path(model_root(cfg))/assets['model_source'],cache)
        (cache/'models--roberta-base').symlink_to(
            Path(model_root(cfg))/assets['roberta_source'],target_is_directory=True)
    root,logs,controls=paths['root'],paths['logs'],paths['controls']
    secret=paths['secrets']/'deepseek'
    facts=json.loads(Path(cfg['environment_record']).read_text())['environments']
    qwen_facts=json.loads(Path(cfg['qwen_environment_record']).read_text())
    if any(qwen_facts[key]!=facts['qwen3_omni'][key] for key in ('python','model','revision')):
        raise ValueError('The two image Qwen installation records differ')
    env=dict(os.environ,MODEL_ROOT=model_root(cfg),SERVICE_SECRET_FILE=str(secret),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',
             PYTHONPATH=str(config_path.parent),HF_HOME=str(paths['huggingface']),XDG_CACHE_HOME=str(paths['cache']),
             TMPDIR=str(paths['temp']),EDITING_AGENT_RUNTIME=str(root),EDITING_AGENT_OUTPUT=str(paths['output']))
    # Model workers and vLLM must not inherit the supervisor's multi-node rendezvous.
    for key in ['RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK','MASTER_ADDR','MASTER_PORT']:
        env.pop(key,None)
    from speech_agent.models.lifecycle import private_json
    processes={};streams={};instance=uuid.uuid4().hex
    services=dict(cfg['nodes'][rank]['services'])
    if rank==cfg['deepseek']['node_index']:services['deepseek']=[]
    def start(name):
        if name in processes and processes[name].poll() is None:raise ValueError('Service already running')
        own_env=dict(env,CUDA_VISIBLE_DEVICES=','.join(map(str,services[name])))
        if name=='qwen':
            own_env=qwen_runtime_environment(cfg,own_env,root)
            command=qwen_command(cfg,facts['qwen3_omni'])
        elif name=='deepseek':command=[facts['main']['python'],'-m','deployment.services.deepseek_relay','--config',str(config_path)]
        else:command=[facts['main']['python'],'-m','deployment.services.model_service','--config',str(config_path),'--engine',name,'--node-root',str(root)]
        streams[name]=(logs/(name+'-'+uuid.uuid4().hex+'.log')).open('xb')
        processes[name]=subprocess.Popen(command,env=own_env,cwd=root,stdin=subprocess.DEVNULL,
            stdout=streams[name],stderr=subprocess.STDOUT,start_new_session=True)
    def stop(name):
        p=processes.get(name)
        if p and p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=cfg['stop_timeout_seconds'])
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL);p.wait()
        if name in streams:streams[name].close()
    stopping=False
    def request_stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    deadline=time.monotonic()+lifetime if lifetime is not None else float('inf')
    try:
        for name in services:start(name)
        while not stopping and time.monotonic()<deadline:
            status=dict(deployment_id=cfg['deployment_id'],node_index=rank,node_instance_id=instance,
                hostname=socket.gethostname(),uid=os.getuid(),gid=os.getgid(),
                root=str(root),secret_file=str(secret),code_snapshot_id=cfg['code_snapshot_id'],
                services={n:{'pid':p.pid,'exit_code':p.poll(),'gpus':services[n]} for n,p in processes.items()})
            private_json(root/'node.json',status)
            private_json(logs/'node.json',status)
            metrics=subprocess.run(['nvidia-smi','--query-gpu=timestamp,index,uuid,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
            with (logs/'gpu-samples.jsonl').open('a') as stream:
                stream.write(json.dumps({'monotonic':time.monotonic(),'exit_code':metrics.returncode,
                                         'rows':metrics.stdout.strip().splitlines()})+'\n')
            for command in controls.glob('*.json'):
                if command.name.endswith('.result.json'):continue
                result=command.with_suffix('.result.json')
                if result.exists():continue
                try:
                    action=json.loads(command.read_text());name=action['service']
                    if name not in services or action['action'] not in {'stop','restart'}:raise ValueError('Unknown service control action')
                    stop(name)
                    if action['action']=='restart':start(name)
                    private_json(result,{'ok':True})
                except Exception as exc:private_json(result,{'ok':False,'error':str(exc)})
            time.sleep(cfg['status_interval_seconds'])
    finally:
        for name in reversed(processes):stop(name)


if __name__=='__main__':main()
