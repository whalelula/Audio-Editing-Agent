"""Cloud model process, independent from all development-machine Agent processes."""
from __future__ import annotations
import argparse
import copy
import json
import os
import re
from pathlib import Path
import secrets
import signal
import threading
import time
import uuid


def trust_image_checkout(repo):
    """Trust this image checkout only, within the cloud service process."""
    index = int(os.environ.get('GIT_CONFIG_COUNT', '0'))
    os.environ[f'GIT_CONFIG_KEY_{index}'] = 'safe.directory'
    os.environ[f'GIT_CONFIG_VALUE_{index}'] = str(Path(repo).resolve())
    os.environ['GIT_CONFIG_COUNT'] = str(index + 1)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--engine',required=True)
    parser.add_argument('--node-root',type=Path,required=True)
    args=parser.parse_args()
    deployment=json.loads(args.config.read_text())
    facts=json.loads(Path(deployment['environment_record']).read_text())['environments']
    engine=args.engine
    trust_image_checkout(facts[engine]['repo'])
    from speech_agent.models.lifecycle import private_json
    from speech_agent.configuration.loader import load_settings,load_credentials
    from speech_agent.models.registry import get_model,implementation
    instance=uuid.uuid4().hex
    root=args.node_root/engine/instance
    root.mkdir(parents=True,mode=0o700)
    project=dict(deployment['project_settings'])
    project['model_services']={**project.get('model_services',{}),'mode':'local','enabled':[engine],
        'artifact_root':str(Path(deployment['persistent_root'])/'artifacts'),
        'deployment_id':deployment['deployment_id'],'code_snapshot_id':deployment['code_snapshot_id']}
    settings_path=root/'settings.json'
    private_json(settings_path,project)
    cfg=load_settings(settings_path,required_engines=[engine])
    cfg[engine].update(python=facts[engine]['python'],repo=facts[engine]['repo'],device='cuda:0')
    if engine=='sam': cfg[engine]['judge_device']='cuda:0'
    spec=get_model(engine)
    if spec.prompt_enhancement:
        wait=deployment['secret_wait_seconds']
        deadline=time.monotonic()+wait if wait is not None else float('inf')
        secret=Path(os.environ['SERVICE_SECRET_FILE'])
        while not secret.is_file():
            if time.monotonic()>deadline: raise RuntimeError('Cloud credential was not provided over SSH before deadline')
            time.sleep(1)
        if not load_credentials({'deepseek':cfg['deepseek']})['deepseek']:
            raise RuntimeError('Missing cloud PE credential')
    if spec.assets:
        checks=implementation(spec.assets)(cfg[engine])
        failed=[item for item in checks if not item['ok']]
        if failed: raise RuntimeError('Cloud model assets failed: '+json.dumps(failed))
    from speech_agent.models.bootstrap import create_worker
    from speech_agent.models.host import ModelHost
    from speech_agent.models.service_http import make_server
    from speech_agent.models.artifacts import service_contract
    from urllib.parse import urlsplit
    token=secrets.token_urlsafe(32)
    token_file=root/'token'
    with os.fdopen(os.open(token_file,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'w') as stream:stream.write(token)
    worker_log=Path(deployment['persistent_root'])/'logs'/args.node_root.name/(engine+'-'+instance+'-worker.log')
    capacity=deployment['model_concurrency'][engine]
    if type(capacity) is not int or capacity<1:
        raise ValueError('Model concurrency must be a positive integer')
    if engine=='sam':
        devices=deployment.get('sam_worker_devices')
        if (not isinstance(devices,list) or len(devices)!=capacity
                or any(type(device) is not int or device<0 for device in devices)):
            raise ValueError('sam_worker_devices must contain one nonnegative logical GPU index per SAM worker')
        inherited=os.environ.get('CUDA_VISIBLE_DEVICES')
        visible=None if inherited is None else [token.strip() for token in inherited.split(',')]
        if visible is not None and (any(not re.fullmatch(r'(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/_-]+)',token)
                                           for token in visible) or len(set(visible))!=len(visible)):
            raise ValueError('SAM inherited CUDA_VISIBLE_DEVICES is disabled or invalid')
        if visible is not None and any(device>=len(visible) for device in devices):
            raise ValueError('sam_worker_devices index is outside inherited CUDA_VISIBLE_DEVICES')
        masks=[str(device) if visible is None else visible[device] for device in devices]
    workers=[]
    for index in range(capacity):
        slot_root=root/('slot-'+str(index))
        slot_root.mkdir(mode=0o700)
        slot_cfg=copy.deepcopy(cfg)
        if engine=='ace_step':slot_cfg[engine]['checkpoint_root']=str(slot_root/'checkpoints')
        log=worker_log.with_name(worker_log.stem+'-slot-'+str(index)+worker_log.suffix)
        worker=create_worker(slot_cfg,engine,log,cwd=slot_root)
        if engine=='sam':
            # JsonlWorker is lazy: isolate before Popen/imports can initialize CUDA.
            worker.env['CUDA_VISIBLE_DEVICES']=masks[index]
        workers.append((worker,slot_cfg))
    host=ModelHost(engine,workers[0][1],workers[0][0],replicas=workers[1:])
    host.instance_id=instance
    url=cfg[engine]['service_url']
    server=make_server(host,token,('127.0.0.1',urlsplit(url).port))
    record=dict(engine=engine,instance_id=instance,url=url,token_file=str(token_file),
                contract=service_contract(host),pid=os.getpid(),worker_log=str(worker_log))
    private_json(args.node_root/(engine+'.json'),record)
    def stop(*_):threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def preload():
        try:host.start()
        except Exception:stop()
    loading=threading.Thread(target=preload,daemon=True);loading.start()
    try:server.serve_forever(poll_interval=.2)
    finally:
        host.close();loading.join(timeout=35);server.server_close()


if __name__=='__main__':main()
