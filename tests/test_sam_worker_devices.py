"""SAM slots select inherited logical GPUs before starting isolated children."""
import json
import os
from pathlib import Path
import sys
import time
import uuid

import pytest


@pytest.fixture
def cloud_workers(tmp_path, monkeypatch):
    from dataclasses import replace
    from deployment.services import model_service
    from speech_agent.configuration import loader
    from speech_agent.models import host, registry

    def build(*, engine='sam', devices=(0, 0, 0, 1, 1, 1), capacity=6, visible='2,3'):
        if visible is None:
            monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
        else:
            monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
        facts=tmp_path/'environments.json'
        facts.write_text(json.dumps({'environments':{engine:{'python':sys.executable,'repo':str(tmp_path)}}}))
        deployment=tmp_path/'cloud.json'
        deployment.write_text(json.dumps({'environment_record':str(facts),'project_settings':{},
            'persistent_root':str(tmp_path/'persistent'),'deployment_id':'test','code_snapshot_id':'test',
            'model_concurrency':{engine:capacity},'sam_worker_devices':devices}))
        node=tmp_path/'node-1';node.mkdir()
        cfg={engine:{'service_url':'http://127.0.0.1:18002','timeout':10,
                     'checkpoint':'fixture','device':'cuda:7'}}
        if engine=='sam':
            cfg[engine].update(judge_device='cuda:6',reranking_candidates=8,predict_spans=True,span_checkpoint='fixture')
        monkeypatch.setattr(loader,'load_settings',lambda *a,**k:cfg)
        spec=replace(registry.get_model(engine),prompt_enhancement=False,assets=None)
        monkeypatch.setattr(registry,'get_model',lambda name:spec)
        monkeypatch.setattr(model_service,'trust_image_checkout',lambda repo:None)
        captured={}
        class ReachedHost(Exception):pass
        def capture(name, config, worker, *, replicas):
            captured.update(config=config,workers=[(worker,config),*replicas])
            raise ReachedHost
        monkeypatch.setattr(host,'ModelHost',capture)
        monkeypatch.setattr(sys,'argv',['model_service','--config',str(deployment),'--engine',engine,'--node-root',str(node)])
        with pytest.raises(ReachedHost):model_service.main()
        return captured['workers']
    return build


@pytest.mark.parametrize('visible, expected',[
    ('2,3',['2']*3+['3']*3),
    ('3,2',['3']*3+['2']*3),
    ('GPU-aaaa-1111,GPU-bbbb-2222',['GPU-aaaa-1111']*3+['GPU-bbbb-2222']*3),
    ('MIG-GPU-aaaa/1/0,MIG-GPU-bbbb/2/0',['MIG-GPU-aaaa/1/0']*3+['MIG-GPU-bbbb/2/0']*3),
    (None,['0']*3+['1']*3),
])
def test_six_sam_slots_select_original_mask_tokens_before_process_start(cloud_workers, visible, expected):
    slots=cloud_workers(visible=visible)
    assert len(slots)==6
    assert [worker.env['CUDA_VISIBLE_DEVICES'] for worker,_ in slots]==expected
    assert all(worker.process is None for worker,_ in slots)
    assert len({id(config) for _,config in slots})==6
    for worker,config in slots:
        assert config['sam']['device']==config['sam']['judge_device']=='cuda:0'
        assert config['sam']['reranking_candidates']==8
        assert config['sam']['predict_spans'] is True
        assert Path(worker.cwd).name.startswith('slot-')


@pytest.mark.parametrize('devices', [[],[0]*5,[0]*7,[0,0,0,1,1,-1],[0,0,0,1,1,2],
                                      [0,0,0,1,1,True],[0,0,0,1,1,'1'],None])
def test_invalid_sam_assignment_fails_before_creating_a_host(cloud_workers, devices):
    with pytest.raises(ValueError,match='sam_worker_devices'):
        cloud_workers(devices=devices)


@pytest.mark.parametrize('visible',['','-1','2,,3','2,2'])
def test_invalid_inherited_mask_is_rejected(cloud_workers, visible):
    with pytest.raises(ValueError,match='CUDA_VISIBLE_DEVICES'):
        cloud_workers(visible=visible)


@pytest.mark.parametrize('engine',['auk','stable_audio','ace_step'])
def test_other_models_keep_existing_config_and_visibility(cloud_workers, engine):
    slots=cloud_workers(engine=engine,capacity=5,visible='3',devices=None)
    assert len(slots)==5
    for index,(worker,config) in enumerate(slots):
        assert worker.env['CUDA_VISIBLE_DEVICES']=='3'
        expected={'service_url':'http://127.0.0.1:18002','timeout':10,'checkpoint':'fixture',
                  'device':'cuda:0','python':sys.executable,'repo':str(Path(worker.cwd).parents[3])}
        if engine=='ace_step':expected['checkpoint_root']=str(Path(worker.cwd)/'checkpoints')
        assert config[engine]==expected


def test_sam_child_sees_single_gpu_at_first_adapter_import(tmp_path, cloud_workers):
    from speech_agent.models.clients import EngineError
    package=tmp_path/'sam_audio';package.mkdir()
    (package/'__init__.py').write_text("import json,os,sys\nfrom pathlib import Path\n"
        "Path(__file__).with_name('import-'+str(os.getpid())+'.json').write_text(json.dumps("
        "{'mask':os.environ.get('CUDA_VISIBLE_DEVICES'),'torch_imported':'torch' in sys.modules}))\n"
        "class SAMAudio: pass\nclass SAMAudioProcessor:\n"
        "    @staticmethod\n    def from_pretrained(path): raise ValueError('SAM fixture import boundary')\n")
    slots=cloud_workers()
    try:
        for worker,config in slots:
            with pytest.raises(EngineError,match='SAM fixture import boundary'):
                worker.request({'op':'load','config':config['sam']})
        assert len({worker.process.pid for worker,_ in slots})==6
        receipts=[json.loads((package/f'import-{worker.process.pid}.json').read_text()) for worker,_ in slots]
        assert [receipt['mask'] for receipt in receipts]==['2']*3+['3']*3
        assert all(receipt['torch_imported'] is False for receipt in receipts)
    finally:
        for worker,_ in slots:worker.close()


def test_six_processing_slots_report_device_and_result_ownership(tmp_path, cloud_workers, capsys):
    from speech_agent.models.host import ModelHost
    slots=cloud_workers()
    script=tmp_path/'probe.py'
    script.write_text("import json,os,sys,time\nfrom pathlib import Path\n"
        "mask=os.environ['CUDA_VISIBLE_DEVICES']\n"
        "for line in sys.stdin:\n    req=json.loads(line)\n    if req['op']!='load':\n"
        "        gate=Path(req['source_path'])\n        gate.with_suffix('.started').touch()\n"
        "        while not gate.exists():time.sleep(.01)\n"
        "    print(json.dumps({'id':req['id'],'ok':True,'result':"
        "{'pid':os.getpid(),'mask':mask,'config':req['config']}}),flush=True)\n")
    for worker,_ in slots:worker.command=[sys.executable,str(script)]
    host=ModelHost('sam',slots[0][1],slots[0][0],replicas=slots[1:])
    try:
        host.start()
        requests=[]
        for index in range(6):
            req={'request_id':uuid.uuid4().hex,'settings':host.settings,'arguments':{
                'op':'separate','source_path':str(tmp_path/f'gate-{index}'),'output_dir':str(tmp_path/f'out-{index}'),
                'description':str(index),'seed':index}}
            host.submit(req);requests.append(req)
        deadline=time.monotonic()+8
        while sum((tmp_path/f'gate-{i}.started').exists() for i in range(6))<6:
            assert time.monotonic()<deadline
            time.sleep(.01)
        status=host.status()
        assert len(status['active_requests'])==6 and status['queued']==0
        assert len({slot['worker_pid'] for slot in status['slots']})==6
        assert [slot['cuda_visible_devices'] for slot in status['slots']]==['2']*3+['3']*3
        assert all(slot['device']==slot['judge_device']=='cuda:0' for slot in status['slots'])
        for index in range(6):(tmp_path/f'gate-{index}').touch()
        deadline=time.monotonic()+8
        while any(host.result(req['request_id'])['status']!='completed' for req in requests):
            assert time.monotonic()<deadline
            time.sleep(.01)
        for req in requests:
            result=host.result(req['request_id'])['result'];meta=result['metadata']['service']
            assert meta['request_id']==req['request_id']
            assert meta['worker_pid']==result['pid']
            assert meta['cuda_visible_devices']==result['mask']==status['slots'][meta['slot']]['cuda_visible_devices']
            assert meta['device']==meta['judge_device']=='cuda:0'
            assert result['config']['device']==result['config']['judge_device']=='cuda:0'
            assert result['config']['reranking_candidates']==8
    finally:host.close()
    events=[json.loads(line) for line in capsys.readouterr().out.splitlines()]
    starts={event['request_id']:event for event in events if event['event']=='inference_started'}
    finishes={event['request_id']:event for event in events if event['event']=='inference_finished'}
    assert len(starts)==len(finishes)==6
    assert max(event['monotonic'] for event in starts.values())<min(event['monotonic'] for event in finishes.values())
    for rid,event in starts.items():
        assert event['worker_pid']==finishes[rid]['worker_pid']
        assert event['cuda_visible_devices']==finishes[rid]['cuda_visible_devices']


def test_layout_accepts_two_sam_gpus_without_changing_other_assignments():
    from deployment.services.node import validate_layout
    nodes=[{'services':{'qwen':[0,1],'auk':[3]}},
           {'services':{'stable_audio':[0],'ace_step':[1],'sam':[2,3]}}]
    validate_layout(nodes,4)
    for name,gpus in [('qwen',[0]),('auk',[2,3])]:
        broken=json.loads(json.dumps(nodes));broken[0]['services'][name]=gpus
        with pytest.raises(ValueError):validate_layout(broken,4)
    nodes[1]['services']['sam']=[1,2]
    with pytest.raises(ValueError,match='exclusive'):validate_layout(nodes,4)
