"""SAM migration discovery uses an explicit record and fresh process binding."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_cloud_external_qwen import external_qwen


@pytest.fixture
def external_sam(external_qwen, monkeypatch):
    f=external_qwen
    f.state['services'].pop('sam')
    f.state['node_index']=f.node['node_index']=1
    f.state['root']='/private/node-1'
    f.node['state_path']='/persistent/node-1/node.json'
    entry=f.node['external_services'].pop('qwen')
    entry['record_path']='/private/sam-revision/node-1/sam.json'
    f.node['external_services']['sam']=entry
    f.registry.update(kind='external_sam_registry',manager='sam-external-v1',service='sam',node_index=1,
                      instance_id='d'*32,gpus=[2,3],original_sam=None,record_path=entry['record_path'])
    f.registry.pop('original_qwen')
    f.registry['runtime_revision'].update(id='sam-revision',kind='external-sam-launch')
    f.registry['runtime_revision_id']='sam-revision'
    f.process['gpus']=[2,3]
    f.process['command']=['python3','-m','deployment.services.model_service','--engine','sam']
    f.registry['command']=f.process['command']
    f.manifest['code']['runtime_revisions']=[dict(revision_id='sam-revision',kind='external-sam-launch',
                                                helper_sha256='a'*64,affected_services=['sam'])]
    f.manifest['services']['sam'].update(node_index=1,gpus=[2,3])
    f.manifest_path.write_text(json.dumps(f.manifest))
    record=dict(engine='sam',instance_id='d'*32,pid=3001,url='http://127.0.0.1:18002',
                token_file='/private/new-sam/token',contract={'inference':{}})
    reads=[]
    def remote(config,node,path):
        path=str(path);reads.append(path)
        if path in [node['state_path'],f.state['root']+'/node.json']:
            return (json.dumps(f.state,indent=3)+'\n').encode()
        if path==entry['registry_path']:return json.dumps(f.registry).encode()
        if path==entry['record_path']:return json.dumps(record).encode()
        if path.endswith('/token'):return b'fixture-token'
        name=Path(path).stem
        if name in ['auk','stable_audio','ace_step']:
            return json.dumps(dict(instance_id=name+'-instance',url='http://127.0.0.1:1',
                                   token_file='/private/'+name+'/token',contract={'inference':{}})).encode()
        raise AssertionError('Unexpected remote read: '+path)
    monkeypatch.setattr(f.connections,'remote_read',remote)
    f.record=record;f.reads=reads
    return f


def test_external_sam_is_added_without_forging_supervisor_state(external_sam):
    f=external_sam
    result=f.connections.read_node_state(f.cfg,f.node)
    assert result['services']==f.state['services']
    assert result['supervisor_services']==f.state['services']
    assert 'sam' not in result['services']
    assert json.loads(result['canonical_node_json'])==f.state
    service=result['effective']['services']['sam']
    assert service['pid']==3001 and service['gpus']==[2,3]
    assert service['instance_id']==f.record['instance_id']
    assert result['external_services']['sam']['process']==f.process


@pytest.mark.parametrize('field,value',[('job_id','wrong'),('node_index',0),('instance_id','qwen-external-'+'d'*32),
                                       ('gpus',[0,1]),('code_snapshot_id','wrong')])
def test_external_sam_rejects_wrong_binding(external_sam, field, value):
    f=external_sam;f.registry[field]=value
    with pytest.raises(ValueError):f.connections.read_node_state(f.cfg,f.node)


def test_external_sam_refuses_a_live_supervisor_sam(external_sam):
    f=external_sam;f.state['services']['sam']={'pid':1234,'exit_code':None,'gpus':[2,3]}
    with pytest.raises(ValueError):f.connections.read_node_state(f.cfg,f.node)


def test_external_sam_requires_absolute_explicit_record_path(external_sam):
    f=external_sam;f.node['external_services']['sam']['record_path']='sam.json'
    with pytest.raises(ValueError,match='record'):f.connections.read_node_state(f.cfg,f.node)


@pytest.mark.parametrize('mismatch',[None,'record_pid','record_instance','health_instance'])
def test_connect_uses_external_sam_record_and_binds_health(external_sam,monkeypatch,mismatch):
    import httpx
    from speech_agent.models import remote
    f=external_sam
    if mismatch=='record_pid':f.record['pid']=9999
    if mismatch=='record_instance':f.record['instance_id']='e'*32
    monkeypatch.setattr(f.connections,'control',lambda *a:SimpleNamespace(returncode=0))
    monkeypatch.setattr(f.connections,'deliver_secret',lambda *a,**kw:None)
    monkeypatch.setattr(remote,'http_call',lambda *a,**kw:{'loaded':True,
        'instance_id':'e'*32 if mismatch=='health_instance' else 'd'*32})
    class Client:
        def __init__(self,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def get(self,url):return SimpleNamespace(raise_for_status=lambda:None,json=lambda:{'instance_id':'deepseek-instance'})
    monkeypatch.setattr(httpx,'Client',Client)
    if mismatch:
        with pytest.raises(ValueError,match='SAM'):f.connections.connect(f.cfg)
        return
    f.connections.connect(f.cfg)
    assert f.node['external_services']['sam']['record_path'] in f.reads
    assert f.state['root']+'/sam.json' not in f.reads
    report=json.loads((Path(f.cfg['client_root'])/'connection-report.json').read_text())
    assert report['services']['sam']['instance_id']=='d'*32
    assert report['services']['sam']['node_index']==1
    assert report['services']['sam']['gpus']==[2,3]
    assert report['services']['sam']['management']=='external'
    assert report['nodes'][0]['state']['services']==f.state['services']
