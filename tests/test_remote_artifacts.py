"""Real loopback transfers with disjoint client/server roots; no GPU required."""
import io
import json
import sys
import threading
import time
import uuid
from pathlib import Path

import httpx
import pytest

from speech_agent.models.clients import JsonlWorker, EngineError


@pytest.fixture
def remote_service(tmp_path):
    from speech_agent.models.host import ModelHost
    from speech_agent.models.service_http import make_server
    from speech_agent.models.artifacts import service_contract
    server_root = tmp_path/'server'
    client_root = tmp_path/'client'
    server_root.mkdir(); client_root.mkdir()
    script = server_root/'worker.py'
    script.write_text('''import json,sys,time,os
from pathlib import Path
for line in sys.stdin:
 r=json.loads(line)
 if r['op']=='load': result={'loaded':True}
 else:
  if r.get('description')=='slow': time.sleep(10)
  out=Path(r['output_dir']);out.mkdir(parents=True,exist_ok=True)
  src=r.get('source_path')
  assert src is None or '/server/' in src, src
  assert r.get('reference_audio_path') is None or '/server/' in r['reference_audio_path']
  data=Path(src).read_bytes() if src else b'generated-audio'
  target=out/'candidate'/'target.wav';target.parent.mkdir();target.write_bytes(data)
  residual=out/'residual.wav';residual.write_bytes(data)
  metadata={'input':src,'candidate_records':[{'target_path':str(target),'residual_path':str(residual)}]}
  trace=out/'trace.json';trace.write_text(json.dumps(metadata))
  result={'target_path':str(target),'residual_path':str(residual),'trace_path':str(trace),'metadata':metadata}
 print(json.dumps({'id':r['id'],'ok':True,'result':result}),flush=True)
''')
    cfg={'sam':{'checkpoint':'/cloud/weights','device':'cuda:0','reranking_candidates':8},
         'model_services':{'artifact_root':str(server_root/'artifacts'),
                           'deployment_id':'test-deployment','code_snapshot_id':'test-code'}}
    worker=JsonlWorker([sys.executable,str(script)],log_path=server_root/'worker.log',timeout=15)
    host=ModelHost('sam',cfg,worker);host.start()
    server=make_server(host,'test-token',('127.0.0.1',0))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_address[1]}'
    token_file=client_root/'token';token_file.write_text('test-token')
    connection={'protocol_version':'audio-artifacts/1','deployment_id':'test-deployment',
                'services':{'sam':{'url':url,'token_file':str(token_file),
                                    'instance_id':host.instance_id,'contract':service_contract(host)}}}
    connections=client_root/'connections.json';connections.write_text(json.dumps(connection))
    client_cfg={'sam':dict(cfg['sam'],checkpoint='/not-on-client/weights',device='cuda:9',service_url=url),
                'model_services':{'mode':'remote','connection_file':str(connections)}}
    try:
        yield host,client_cfg,client_root,server_root,url
    finally:
        server.shutdown();server.server_close();thread.join();host.close()


def args(root, description='speech'):
    source=root/'source.wav';source.write_bytes(b'fixture-wave')
    return {'op':'separate','source_path':str(source),'output_dir':str(root/'out'),
            'description':description,'seed':0}


def test_all_artifacts_and_nested_trace_are_local(remote_service):
    from speech_agent.models.remote import RemoteWorker
    host,cfg,client,server,_=remote_service
    result=RemoteWorker(cfg,'sam').request(args(client))
    assert Path(result['target_path']).read_bytes()==b'fixture-wave'
    trace=json.loads(Path(result['trace_path']).read_text())
    for value in [result['target_path'], result['residual_path'], result['trace_path'],
                  trace['candidate_records'][0]['target_path']]:
        assert Path(value).is_relative_to(client)
    assert trace['input']==str(client/'source.wav')
    assert result['metadata']['service']['protocol_version']=='audio-artifacts/1'
    assert result['metadata']['service']['instance_id']==host.instance_id
    assert len(result['metadata']['transfer']['artifacts'])==3
    assert not (server/'source.wav').exists()


def test_disconnect_then_collect_does_not_resubmit(remote_service, monkeypatch):
    from speech_agent.models.remote import RemoteWorker
    from speech_agent.models.artifact_client import ArtifactClient
    host,cfg,client,_,_=remote_service
    worker=RemoteWorker(cfg,'sam')
    original=ArtifactClient.download
    monkeypatch.setattr(ArtifactClient,'download',lambda *a,**k: (_ for _ in ()).throw(EngineError('lost download')))
    with pytest.raises(EngineError,match='lost download'):
        worker.request(args(client))
    assert len(host.jobs)==1
    receipt=next((client/'out').glob('remote-*/request.json'))
    monkeypatch.setattr(ArtifactClient,'download',original)
    result=ArtifactClient(cfg,'sam').resume(receipt)
    assert Path(result['target_path']).is_file()
    assert len(host.jobs)==1


def test_remote_start_exit_never_owns_cloud_service(remote_service, monkeypatch):
    from speech_agent.models.lifecycle import prepared_model_services, stop_service
    host,cfg,_,_,_=remote_service
    cfg['model_services']['enabled']=['sam']
    import speech_agent.models.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle,'_ready_service',lambda *a: pytest.fail('local lifecycle used'))
    with prepared_model_services(cfg) as services: assert services['sam']['loaded']
    assert host.status()['loaded']
    with pytest.raises(EngineError,match='remote'):
        stop_service(cfg,'sam')


def test_portable_contract_rejects_inference_change(remote_service):
    from speech_agent.models.remote import check_service
    _,cfg,_,_,_=remote_service
    assert check_service(cfg,'sam')['loaded']
    cfg['sam']['reranking_candidates']=1
    with pytest.raises(EngineError,match='configuration'):
        check_service(cfg,'sam')


def test_upload_incomplete_never_becomes_input(tmp_path):
    from speech_agent.models.artifacts import ArtifactStore
    store=ArtifactStore(tmp_path)
    fid=uuid.uuid4().hex
    with pytest.raises(ValueError,match='Incomplete'):
        store.upload(fid,io.BytesIO(b'partial'),20)
    with pytest.raises(ValueError,match='uploaded'):
        store.input_path({'file_id':fid})


def test_arbitrary_cloud_paths_and_duplicate_request_rejected(remote_service):
    from speech_agent.models.artifacts import service_contract
    host,_,_,_,url=remote_service
    request={'request_id':uuid.uuid4().hex,'contract':service_contract(host),
             'arguments':{'op':'separate','source_path':'/etc/passwd','description':'speech','seed':0}}
    with httpx.Client(trust_env=False,headers={'Authorization':'Bearer test-token'}) as c:
        response=c.post(url+'/v1/requests',json=request)
        assert response.status_code==409
        assert len(host.jobs)==0
        assert c.post(url+'/requests',json={}).status_code==409


def test_missing_output_does_not_report_local_success(remote_service,monkeypatch):
    from speech_agent.models.remote import RemoteWorker
    from speech_agent.models.artifact_client import ArtifactClient
    host,cfg,client,_,_=remote_service
    original=ArtifactClient.download
    def remove_then_download(self,receipt,job,**kwargs):
        Path(next(iter(host.jobs.values()))['arguments']['output_dir'],'residual.wav').unlink()
        return original(self,receipt,job,**kwargs)
    monkeypatch.setattr(ArtifactClient,'download',remove_then_download)
    with pytest.raises(EngineError): RemoteWorker(cfg,'sam').request(args(client))
    assert not list((client/'out').glob('remote-*/complete.json'))


def test_remote_paths_do_not_require_local_model_installation(tmp_path):
    from speech_agent.configuration.paths import resolve_required_paths
    cfg={'sam':{'python':'$CLOUD_PYTHON','checkpoint':'$CLOUD_WEIGHTS'},
         'model_services':{'mode':'remote','connection_file':str(tmp_path/'connections.json')},
         '_installation':{'engines':{}}}
    assert resolve_required_paths(cfg,['sam'])['sam']['checkpoint']=='$CLOUD_WEIGHTS'


def test_generation_and_reference_use_file_ids(remote_service):
    from speech_agent.models.artifacts import ArtifactStore
    host,_,_,server,_=remote_service
    store=ArtifactStore(server/'reference-test')
    fid=uuid.uuid4().hex
    store.upload(fid,io.BytesIO(b'reference'),9)
    assert Path(store.input_path({'file_id':fid})).read_bytes()==b'reference'
    # The actual ACE-Step argument whitelist includes reference_audio_path.
    from speech_agent.models.registry import get_model
    assert 'reference_audio_path' in get_model('ace_step').arguments
    from speech_agent.models.remote import RemoteWorker
    _,cfg,client,_,_=remote_service
    payload=args(client);payload['source_path']=None
    result=RemoteWorker(cfg,'sam').request(payload)
    assert Path(result['target_path']).read_bytes()==b'generated-audio'


def test_cancel_one_request_preserves_other_host_and_reloads(remote_service):
    from speech_agent.models.remote import RemoteWorker
    host,cfg,client,_,_=remote_service
    worker=RemoteWorker(cfg,'sam'); failures=[]
    def run():
        try: worker.request(args(client,'slow'))
        except EngineError as exc: failures.append(str(exc))
    thread=threading.Thread(target=run);thread.start()
    deadline=time.monotonic()+5
    while not host.status()['busy'] and time.monotonic()<deadline: time.sleep(.01)
    assert host.status()['busy']
    instance=host.instance_id
    worker.cancel();thread.join(timeout=5)
    assert not thread.is_alive() and failures
    assert host.instance_id==instance and host.phase=='unloaded'
    result=RemoteWorker(cfg,'sam').request(args(client))
    assert Path(result['target_path']).is_file()
    assert host.load_count==2


def test_cancel_during_download_does_not_publish_success(remote_service,monkeypatch):
    from speech_agent.models.remote import RemoteWorker
    from speech_agent.models.artifact_client import ArtifactClient
    _,cfg,client,_,_=remote_service
    entered=threading.Event();release=threading.Event();results=[];failures=[]
    original=ArtifactClient.download
    def delay(self,receipt,job,**kwargs):
        entered.set();assert release.wait(5)
        return original(self,receipt,job,**kwargs)
    monkeypatch.setattr(ArtifactClient,'download',delay)
    worker=RemoteWorker(cfg,'sam')
    def invoke():
        try:results.append(worker.request(args(client)))
        except EngineError as exc:failures.append(str(exc))
    thread=threading.Thread(target=invoke);thread.start()
    assert entered.wait(5)
    worker.cancel();release.set();thread.join(timeout=5)
    assert not thread.is_alive()
    assert failures and not results
    assert not list((client/'out').glob('remote-*/complete.json'))
    monkeypatch.setattr(ArtifactClient,'download',original)
    receipt=next((client/'out').glob('remote-*/request.json'))
    assert Path(ArtifactClient(cfg,'sam').resume(receipt)['target_path']).is_file()


def test_disconnected_result_survives_host_history_eviction(remote_service):
    from speech_agent.models.artifacts import service_contract
    host,_,_,_,url=remote_service
    first=None
    with httpx.Client(trust_env=False,headers={'Authorization':'Bearer test-token'}) as client:
        for i in range(257):
            rid=uuid.uuid4().hex
            response=client.post(url+'/v1/requests',json={'request_id':rid,'contract':service_contract(host),
                'arguments':{'op':'separate','source_path':None,'description':'speech','seed':0}})
            assert response.status_code==202,response.text
            if i==0:
                first=rid;deadline=time.monotonic()+5
                while host.result(rid)['status']!='completed' and time.monotonic()<deadline:time.sleep(.001)
                assert host.result(rid)['status']=='completed'
        assert first not in host.jobs
        recovered=client.get(url+'/v1/requests/'+first)
        assert recovered.status_code==200,recovered.text
        job=recovered.json();assert job['status']=='completed'
        artifact=job['artifacts'][0]
        response=client.get(url+'/v1/requests/'+first+'/files/'+artifact['file_id'])
        assert response.status_code==200
        assert len(response.content)==artifact['size']
