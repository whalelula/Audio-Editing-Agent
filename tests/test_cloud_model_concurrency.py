"""Capacity and cancellation checks with independently running real child processes."""
import json
from pathlib import Path
import sys
import time
import uuid

import pytest

from speech_agent.models.clients import JsonlWorker
from speech_agent.models.host import ModelHost


def until(condition):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(.01)
    pytest.fail('condition did not become true')


@pytest.mark.parametrize('capacity', [2, 5])
def test_process_capacity_queue_and_isolated_cancel(tmp_path, capacity):
    script = tmp_path/'worker.py'
    script.write_text("""import json, os, sys, time
from pathlib import Path
for line in sys.stdin:
    request=json.loads(line)
    if request['op']!='load':
        gate=Path(request['source_path'])
        gate.with_suffix('.started').write_text(str(os.getpid()))
        while not gate.exists():time.sleep(.01)
    print(json.dumps({'id':request['id'],'ok':True,'result':{'pid':os.getpid()}}),flush=True)
""")
    cfg={'sam':{'checkpoint':'fixture','timeout':10}}
    workers=[JsonlWorker([sys.executable,str(script)],timeout=10,log_path=tmp_path/f'{i}.log')
             for i in range(capacity)]
    host=ModelHost('sam',cfg,workers[0],replicas=[(worker,cfg) for worker in workers[1:]])
    try:
        host.start()
        requests=[]
        for i in range(capacity+1):
            request={'request_id':uuid.uuid4().hex,'settings':host.settings,
                     'arguments':{'op':'separate','source_path':str(tmp_path/f'gate-{i}'),
                                  'description':str(i),'output_dir':str(tmp_path/f'out-{i}'),'seed':i}}
            host.submit(request)
            requests.append(request)
        until(lambda:sum((tmp_path/f'gate-{i}.started').exists() for i in range(capacity))==capacity)
        status=host.status()
        assert status['max_concurrency']==capacity
        assert len(status['active_requests'])==capacity and status['queued']==1
        pids=[int((tmp_path/f'gate-{i}.started').read_text()) for i in range(capacity)]
        assert len(set(pids))==capacity
        assert not (tmp_path/f'gate-{capacity}.started').exists()
        host.cancel(requests[0]['request_id'])
        until(lambda:(tmp_path/f'gate-{capacity}.started').exists())
        # Cancelling an already cancelled request cannot kill the replacement.
        replacement=int((tmp_path/f'gate-{capacity}.started').read_text())
        assert replacement not in pids
        host.cancel(requests[0]['request_id'])
        for i in range(1,capacity):
            assert host.result(requests[i]['request_id'])['status']=='running'
            assert int((tmp_path/f'gate-{i}.started').read_text())==pids[i]
        for i in range(1,capacity+1):(tmp_path/f'gate-{i}').touch()
        until(lambda:all(host.result(r['request_id'])['status']=='completed' for r in requests[1:]))
        assert host.result(requests[0]['request_id'])['status']=='cancelled'
        results=[host.result(r['request_id'])['result'] for r in requests[1:]]
        assert len({r['pid'] for r in results})==capacity
        assert all('slot' in r['metadata']['service'] for r in results)
    finally:
        host.close()
    assert all(worker.process is None for worker in workers)


def test_failure_retires_only_affected_process(tmp_path):
    script=tmp_path/'worker.py'
    script.write_text("""import json, os, sys
for line in sys.stdin:
    req=json.loads(line)
    print(json.dumps({'id':req['id'],'ok':req.get('description')!='fail',
                      'error':'inference failed','result':{'pid':os.getpid()}}),flush=True)
""")
    cfg={'sam':{'checkpoint':'fixture','timeout':5}}
    worker=JsonlWorker([sys.executable,str(script)],log_path=tmp_path/'worker.log')
    host=ModelHost('sam',cfg,worker)
    try:
        host.start()
        pid=worker.process.pid
        failed={'request_id':uuid.uuid4().hex,'settings':host.settings,'arguments':
                {'op':'separate','description':'fail','source_path':'x','output_dir':'y','seed':0}}
        host.submit(failed)
        until(lambda:host.result(failed['request_id'])['status']=='failed')
        assert worker.process is None
        good={**failed,'request_id':uuid.uuid4().hex,'arguments':{**failed['arguments'],'description':'ok'}}
        host.submit(good)
        until(lambda:host.result(good['request_id'])['status']=='completed')
        assert host.result(good['request_id'])['result']['pid']!=pid
    finally:host.close()


@pytest.mark.parametrize('result_pid, passes', [(202, True), (999, False)])
def test_cloud_verifier_accepts_lazy_slot_without_accepting_wrong_pid(tmp_path, monkeypatch, result_pid, passes):
    from contextlib import nullcontext
    from scripts.cloud import verify_services
    from speech_agent.models import clients, registry, remote
    before={'instance_id':'service','slots':[
        {'slot':0,'loaded':True,'worker_pid':101,'load_count':1},
        {'slot':1,'loaded':False,'worker_pid':None,'load_count':0}]}
    after={'instance_id':'service','slots':[
        {'slot':0,'loaded':True,'worker_pid':101,'load_count':1},
        {'slot':1,'loaded':True,'worker_pid':202,'load_count':1}]}
    states=iter([before,after])
    monkeypatch.setattr(remote,'check_service',lambda *a,**k:next(states))
    monkeypatch.setattr(clients,'EngineManager',lambda cfg:nullcontext(object()))
    monkeypatch.setattr(registry,'implementation',lambda path:lambda *a:{'result':{'metadata':{
        'service':{'slot':1,'worker_pid':result_pid,'load_count':1}}}})
    monkeypatch.setattr(verify_services,'check_result',lambda *a:'request')
    if passes:
        result=verify_services.model_case('sam',{},tmp_path/'source.wav',tmp_path/'result')
        assert result['request_ids']==['request']
    else:
        with pytest.raises(ValueError,match='loaded process slot'):
            verify_services.model_case('sam',{},tmp_path/'source.wav',tmp_path/'result')


def test_cloud_primary_worker_receives_its_private_checkpoint_config(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from deployment.services import model_service
    from speech_agent.configuration import loader
    from speech_agent.models import bootstrap, host, registry
    facts=tmp_path/'environments.json'
    facts.write_text(json.dumps({'environments':{'ace_step':{'python':sys.executable,'repo':str(tmp_path)}}}))
    deployment=tmp_path/'cloud.json'
    deployment.write_text(json.dumps({'environment_record':str(facts),'project_settings':{},
        'persistent_root':str(tmp_path/'persistent'),'deployment_id':'test','code_snapshot_id':'test',
        'model_concurrency':{'ace_step':5}}))
    node=tmp_path/'node-1';node.mkdir()
    cfg={'ace_step':{'service_url':'http://127.0.0.1:18005'}}
    monkeypatch.setattr(loader,'load_settings',lambda *a,**k:cfg)
    monkeypatch.setattr(registry,'get_model',lambda engine:SimpleNamespace(prompt_enhancement=False,assets=None))
    monkeypatch.setattr(model_service,'trust_image_checkout',lambda repo:None)
    monkeypatch.setattr(bootstrap,'create_worker',lambda config,*a,**k:SimpleNamespace(config=config))
    captured={}
    class ReachedHost(Exception):pass
    def capture(engine,config,worker,**kwargs):
        captured.update(config=config,worker=worker,replicas=kwargs['replicas'])
        raise ReachedHost
    monkeypatch.setattr(host,'ModelHost',capture)
    monkeypatch.setattr(sys,'argv',['model_service','--config',str(deployment),'--engine','ace_step','--node-root',str(node)])
    with pytest.raises(ReachedHost):model_service.main()
    primary=captured['config']['ace_step']['checkpoint_root']
    assert primary==captured['worker'].config['ace_step']['checkpoint_root']
    paths=[primary]+[config['ace_step']['checkpoint_root'] for _,config in captured['replicas']]
    assert len(set(paths))==5
    assert all(Path(path).parent.name==f'slot-{index}' for index,path in enumerate(paths))
