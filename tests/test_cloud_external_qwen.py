import copy
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def external_qwen(tmp_path, monkeypatch):
    from scripts.cloud import connections
    names=['qwen','sam','auk','stable_audio','ace_step','deepseek']
    services={name:dict(pid=1995+i,exit_code=1 if name=='qwen' else None,
                        gpus=[0,1] if name=='qwen' else ([] if name=='deepseek' else [i+1])) for i,name in enumerate(names)}
    state=dict(deployment_id='deployment',code_snapshot_id='snapshot',node_index=0,node_instance_id='node-instance',
               uid=9000,gid=9000,root='/private/node-0',secret_file='/private/node-0/.secrets/deepseek',services=services)
    process=dict(pid=3001,pgid=3001,session_id=3001,start_ticks=87654,boot_id='boot-id',
                 uids=[9000]*4,gids=[9000]*4,gpus=[0,1],state='S',checked_at='2026-11-10T12:00:00Z',
                 command=['python3','-m','vllm.entrypoints.openai.api_server'],cwd='/private/recovery')
    entry=dict(registry_path='/private/recovery/registry.json',
               status_command=['python3','/private/recovery/helper.py','status','--registry','/private/recovery/registry.json'],
               stop_command=['python3','/private/recovery/helper.py','stop','--registry','/private/recovery/registry.json'])
    revision=dict(id='qwen-revision',kind='external-qwen-launch',helper_sha256='a'*64)
    registry=dict(schema_version=1,kind='external_qwen_registry',management='external',manager='qwen-external-v1',service='qwen',
                  deployment_id='deployment',job_id='job',image_digest='sha256:'+'b'*64,code_snapshot_id='snapshot',
                  runtime_revision_id=revision['id'],runtime_revision=revision,node_index=0,node_instance_id='node-instance',
                  instance_id='qwen-external-'+'c'*32,original_qwen=copy.deepcopy(services['qwen']),uid=9000,gid=9000,gpus=[0,1],
                  pid=3001,pgid=3001,sid=3001,start_ticks=87654,boot_id='boot-id',started_at='2026-11-10T11:59:00Z',
                  command=['python3','-m','vllm.entrypoints.openai.api_server'],cwd='/private/recovery',log_path='/persistent/qwen.log',
                  registry_path=entry['registry_path'],lifecycle=dict(status_argv=entry['status_command'],stop_argv=entry['stop_command']),
                  process={k:process[k] for k in ['pid','pgid','session_id','start_ticks','uids','gids']},binding={})
    manifest=dict(schema_version=1,protocol_version='audio-artifacts/1',deployment_id='deployment',status='submitted',checked_at='2026-11-10T12:00:00Z',
                  client_config_path=str(tmp_path/'client.json'),connection_file=str(tmp_path/'connections.json'),
                  image=dict(manifest_path='/image.json',reference='image:tag',digest=registry['image_digest']),
                  code=dict(snapshot_id='snapshot',snapshot_path='/snapshot',runtime_revisions=[dict(revision_id='qwen-revision',kind='external-qwen-launch',helper_sha256='a'*64,affected_services=['qwen'])]),
                  job=dict(id='job',portal_url=None,vc=None,workspace=None,region=None,allocated_gpus=8,sla_tier='standard'),
                  services={name:dict(ready=False,instance_id=None,node_index=0,gpus=v['gpus'],client_url=None,cloud_url=None,identity={},report_path=None) for name,v in services.items()},
                  ssh=dict(config_path=None,nodes=[],commands=dict(connect=[],status=[],disconnect=[])),
                  verification=dict(passed=False,unverified=names,checks={name:dict(passed=False,kind='not_run',report_path=None,request_ids=[]) for name in names+['ssh','artifacts','parallel','cancellation']}))
    manifest_path=tmp_path/'manifest.json';manifest_path.write_text(json.dumps(manifest))
    node=dict(node_index=0,host='fixture.example',port=22,user='azureuser',state_path='/persistent/node-0/node.json',external_services={'qwen':entry},
              forwards=[dict(service=name,local_port=28001+i,remote_port=18001+i) for i,name in enumerate(names)])
    cfg=dict(deployment_id='deployment',code_snapshot_id='snapshot',manifest_path=str(manifest_path),nodes=[node],
             client_root=str(tmp_path/'client'),socket_dir=str(tmp_path/'s'),known_hosts_file=str(tmp_path/'hosts'),identity_file='/keys/fixture',
             config_path=str(tmp_path/'ssh.json'),record_wait_seconds=1,qwen_model='Qwen',deepseek_model='DeepSeek',credential_source='/never-read-real-secret')
    raw=json.dumps(state,indent=3)+'\n'
    def remote(config,node,path):
        path=str(path)
        if path in [node['state_path'],state['root']+'/node.json']:return raw.encode()
        if path==entry['registry_path']:return json.dumps(registry).encode()
        if path.endswith('/token'):return b'fixture-token'
        name=Path(path).stem
        if name in ['sam','auk','stable_audio','ace_step']:
            return json.dumps(dict(instance_id=name+'-instance',url='http://127.0.0.1:1',token_file='/private/'+name+'/token',contract={'inference':{}})).encode()
        raise AssertionError('Unexpected remote read: '+path)
    monkeypatch.setattr(connections,'remote_read',remote)
    monkeypatch.setattr(connections,'read_process_identity',lambda *a:copy.deepcopy(process),raising=False)
    return SimpleNamespace(connections=connections,cfg=cfg,node=node,state=state,raw=raw,process=process,registry=registry,manifest=manifest,manifest_path=manifest_path)


def test_external_qwen_preserves_supervisor_and_uses_live_identity(external_qwen):
    f=external_qwen
    result=f.connections.read_node_state(f.cfg,f.node)
    assert 'effective' in result
    assert result['services']['qwen']==f.state['services']['qwen']
    assert result['supervisor_services']==f.state['services']
    assert result['canonical_node_json']==f.raw
    assert result['effective']['services']['qwen']['pid']==3001
    assert result['effective']['services']['qwen']['instance_id']==f.registry['instance_id']
    assert result['effective']['services']['qwen']['management']=='external'
    assert result['external_services']['qwen']['process']['start_ticks']==87654


@pytest.mark.parametrize('field,value',[
    ('job_id','other-job'),('image_digest','sha256:wrong'),('code_snapshot_id','other-snapshot'),
    ('node_index',1),('node_instance_id','other-node'),('uid',9001),('gid',9001),('gpus',[2,3]),
])
def test_registry_wrong_binding_is_rejected(external_qwen,field,value):
    f=external_qwen;f.registry[field]=value
    with pytest.raises(ValueError):f.connections.read_node_state(f.cfg,f.node)


@pytest.mark.parametrize('field,value',[
    ('pid',3002),('start_ticks',87655),('boot_id','new-boot'),('uids',[9001]*4),
    ('gids',[9001]*4),('gpus',[2,3]),('pgid',3002),('session_id',3002),('state','Z'),
    ('command',['python3','-m','different_server']),('cwd','/different/recovery'),
])
def test_reused_dead_or_changed_process_is_rejected(external_qwen,field,value):
    f=external_qwen;f.process[field]=value
    with pytest.raises(ValueError):f.connections.read_node_state(f.cfg,f.node)


def test_registry_alone_does_not_prove_liveness(external_qwen,monkeypatch):
    f=external_qwen
    monkeypatch.setattr(f.connections,'read_process_identity',lambda *a:(_ for _ in ()).throw(ProcessLookupError('process ended')),raising=False)
    with pytest.raises(ProcessLookupError):f.connections.read_node_state(f.cfg,f.node)


def test_unregistered_runtime_revision_is_rejected(external_qwen):
    f=external_qwen;f.manifest['code']['runtime_revisions']=[]
    f.manifest_path.write_text(json.dumps(f.manifest))
    with pytest.raises(ValueError):f.connections.read_node_state(f.cfg,f.node)


def test_registered_status_command_must_match_registry(external_qwen):
    f=external_qwen;f.node['external_services']['qwen']['status_command']=['wrong-helper']
    with pytest.raises(ValueError):f.connections.read_node_state(f.cfg,f.node)


@pytest.mark.parametrize('action',['stop-service','restart-service'])
def test_supervisor_controls_never_target_external_qwen(external_qwen,monkeypatch,action):
    f=external_qwen;f.node['remote_root']=f.state['root']
    Path(f.cfg['config_path']).write_text(json.dumps(f.cfg))
    monkeypatch.setattr(f.connections.sys,'argv',['connections',action,'--service','qwen','--config',f.cfg['config_path']])
    def forbidden(*a,**kw):raise AssertionError('supervisor control was submitted')
    monkeypatch.setattr(f.connections.subprocess,'run',forbidden)
    with pytest.raises(ValueError,match='externally managed') as error:f.connections.main()
    assert json.dumps(f.node['external_services']['qwen']['stop_command']) in str(error.value)


def test_connect_publishes_external_instance_and_original_state(external_qwen,monkeypatch):
    import httpx
    from speech_agent.models import remote
    f=external_qwen
    monkeypatch.setattr(f.connections,'control',lambda *a:SimpleNamespace(returncode=0))
    monkeypatch.setattr(f.connections,'deliver_secret',lambda *a,**kw:None)
    monkeypatch.setattr(remote,'http_call',lambda *a,**kw:{'loaded':True})
    class Client:
        def __init__(self,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def get(self,url):return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'instance_id':'deepseek-instance'})
    monkeypatch.setattr(httpx,'Client',Client)
    f.connections.connect(f.cfg)
    report=json.loads((Path(f.cfg['client_root'])/'connection-report.json').read_text())
    assert report['services']['qwen']['instance_id']==f.registry['instance_id']
    assert report['services']['qwen']['management']=='external'
    assert report['nodes'][0]['state']['supervisor_services']['qwen']['pid']==1995
    assert report['nodes'][0]['state']['external_services']['qwen']['process']['pid']==3001
    updated=json.loads(f.manifest_path.read_text())
    assert updated['services']['qwen']['instance_id']==f.registry['instance_id']


def test_proc_reader_checks_a_real_disposable_process(monkeypatch):
    if os.name!='posix':pytest.skip('Linux /proc required')
    from scripts.cloud import connections
    assert hasattr(connections,'read_process_identity')
    run=subprocess.run
    command=[sys.executable,'-c','import time; time.sleep(30)']
    child=subprocess.Popen(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0,1'},start_new_session=True)
    try:
        monkeypatch.setattr(connections,'ssh_base',lambda *a:[])
        monkeypatch.setattr(connections.subprocess,'run',lambda command,**kw:run(shlex.split(command[0]),**kw))
        result=connections.read_process_identity({}, {}, child.pid)
        assert result['pid']==child.pid
        assert result['pgid']==child.pid and result['session_id']==child.pid
        assert result['uids']==[os.getuid()]*4 and result['gids']==[os.getgid()]*4
        assert result['gpus']==[0,1] and result['start_ticks']>0 and result['boot_id']
        assert {'command','cwd'}.issubset(result)
        assert result['command']==command
        assert result['cwd']==str(Path.cwd().resolve())
    finally:
        child.terminate();child.wait(timeout=5)
