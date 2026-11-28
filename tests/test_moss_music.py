"""Native ordered audio requests and owned SGLang lifecycle without a GPU."""
import importlib
import json
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf


def backend():
    try:
        return importlib.import_module('speech_agent.models.moss_music.runtime')
    except ModuleNotFoundError:
        pytest.fail('MOSS backend is absent')


@pytest.fixture
def local_moss(tmp_path, monkeypatch):
    # No-GPU stand-in: default tests must not depend on the runner's mask.
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    repo = tmp_path/'source'
    package = repo/'python/sglang'
    package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    (package/'launch_server.py').write_text('''import argparse,json,os,sys,time
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--port',type=int);p.add_argument('--model-path');a,unknown=p.parse_known_args()
root=Path(a.model_path)
(root/'launch.json').write_text(json.dumps({'argv':sys.argv,'pid':os.getpid(),'pgid':os.getpgrp(),'env':{k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_ENDPOINT')}}))
if (root/'fail-start').exists():sys.exit(3)
class H(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_GET(self):
  if (root/'slow-start').exists():time.sleep(2)
  self.send_response(200);self.end_headers();self.wfile.write(b'{}')
 def do_POST(self):
  body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  (root/'payload.json').write_text(json.dumps(body))
  if 'SLOW' in body['text']:time.sleep(3)
  if 'DIE' in body['text']:os._exit(7)
  answer='Evidence only.'
  if 'BIG' in body['text']:answer='x'*1100000
  response={'text':answer,'meta_info':{'finish_reason':{'type':'length' if 'PARTIAL' in body['text'] else 'stop'},'completion_tokens':4}}
  if 'BAD' in body['text']:response={'text':123}
  self.send_response(200);self.end_headers();self.wfile.write(json.dumps(response).encode())
HTTPServer(('127.0.0.1',a.port),H).serve_forever()
''')
    weights = tmp_path/'weights'
    weights.mkdir()
    for name in ('tokenizer_config.json','preprocessor_config.json','chat_template.jinja',
                 'configuration_moss_music.py','modeling_moss_music.py','processing_moss_music.py',
                 'vocab.json','merges.txt','special_tokens_map.json','added_tokens.json','generation_config.json'):
        (weights/name).write_text('{}')
    (weights/'config.json').write_text(json.dumps({'audio_config':{'conv_chunksize':16,'max_source_positions':400,'keep':True}}))
    (weights/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'w':'model-1.safetensors'}}))
    (weights/'model-1.safetensors').write_bytes(b'weights')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    a,b=tmp_path/'a.wav',tmp_path/'b.wav'
    sf.write(a,np.zeros(16000),16000)
    sf.write(b,np.zeros(32000),16000)
    cfg=dict(repo=str(repo),python=sys.executable,checkpoint=str(weights),device='cuda:0',
             internal_port=port,timeout=5,startup_timeout=3,offline=True)
    return cfg,a,b,tmp_path/'out'


@pytest.mark.parametrize('visible,device,expected', [
    (None, 'cuda:7', '7'), ('6,7', 'cuda:1', '7'), ('7,6', 'cuda:0', '7'),
    ('GPU-aaaa,GPU-bbbb', 'cuda:1', 'GPU-bbbb'),
    ('MIG-GPU-aaaa/1/0', 'cuda:0', 'MIG-GPU-aaaa/1/0'),
    ('MIG-aaaa,MIG-bbbb', 'cuda:1', 'MIG-bbbb'),
])
def test_launch_narrows_inherited_cuda_mapping_without_touching_parent(local_moss, monkeypatch, visible, device, expected):
    cfg, _, _, _ = local_moss
    if visible is not None:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    runtime = backend().MossMusicRuntime({**cfg, 'device': device})
    try:
        runtime.preload()
        launch = json.loads((Path(cfg['checkpoint'])/'launch.json').read_text())
        assert launch['env']['CUDA_VISIBLE_DEVICES'] == expected
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == visible
    finally:
        runtime.close()


@pytest.mark.parametrize('visible,device', [
    ('', 'cuda:0'), ('-1', 'cuda:0'), ('NoDevFiles', 'cuda:0'),
    ('6,7', 'cuda:2'), ('6,,7', 'cuda:0'), ('6,-1,7', 'cuda:0'),
    ('6,6', 'cuda:0'), ('06,6', 'cuda:0'), ('GPU-aaaa,GPU-aaaa', 'cuda:0'),
    ('GPU-aaaa,GPU-aaaa-bbbb', 'cuda:0'), ('GPU-aaaa,6', 'cuda:0'),
    ('GPU-aaaa,GPU-AAAA', 'cuda:0'),
])
def test_invalid_cuda_mask_rejected_before_actual_child_launch(local_moss, monkeypatch, visible, device):
    cfg, _, _, _ = local_moss
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    runtime = backend().MossMusicRuntime({**cfg, 'device': device})
    try:
        with pytest.raises(ValueError, match='CUDA_VISIBLE_DEVICES'):
            runtime.preload()
        assert runtime.process is None
        assert not (Path(cfg['checkpoint'])/'launch.json').exists()
        assert os.environ['CUDA_VISIBLE_DEVICES'] == visible
    finally:
        runtime.close()


def test_registry_source_imports_and_client_strict_independent_limits(local_moss):
    from speech_agent.models.registry import get_model, enabled_engines
    from speech_agent.models.clients import EngineManager
    cfg,a,b,out=local_moss
    spec=get_model('moss_music')
    assert spec.port==18007 and spec.operation=='analyze' and not spec.prompt_enhancement
    assert spec.installation.source_paths==('python',) and not spec.enabled_by_default
    assert 'moss_music' not in enabled_engines({})
    manager=EngineManager({})
    manager.workers['moss_music']=SimpleNamespace(request=lambda args:args)
    result=manager.music_analyze(str(a),'Describe music',str(out),reference_path=str(b))
    assert result==dict(op='analyze',source_path=str(a),question='Describe music',output_dir=str(out),reference_path=str(b))
    sf.write(b,np.zeros(30*16000+1),16000)
    with pytest.raises(ValueError,match='30'):
        manager.music_analyze(str(a),'Describe music',str(out),reference_path=str(b))
    with pytest.raises(ValueError,match='question'):
        manager.music_analyze(str(a),' '*3,str(out))
    with pytest.raises(ValueError,match='question'):
        manager.music_analyze(str(a),'x'*4097,str(out))


def test_native_order_reuse_fixed_parameters_and_partial_trace(local_moss):
    cfg,a,b,out=local_moss
    runtime=backend().MossMusicRuntime(cfg)
    try:
        runtime.preload()
        child=runtime.process
        result=runtime.analyze(dict(source_path=str(a),reference_path=str(b),question='PARTIAL differences',output_dir=str(out)))
        launch=json.loads((Path(cfg['checkpoint'])/'launch.json').read_text())
        payload=json.loads((Path(cfg['checkpoint'])/'payload.json').read_text())
        assert payload['audio_data']==[str(a),str(b)]
        assert payload['sampling_params']=={'temperature':0.0,'max_new_tokens':1024}
        assert 'first audio is A' in payload['text'] and 'second is B' in payload['text']
        assert 'Do not judge task success' in payload['text']
        assert '<|audio' not in payload['text']
        assert result['completion_status']=='partial' and result['finish_reason']=='length'
        assert result['answer']=='Evidence only.' and result['warnings']
        assert [v['label'] for v in result['inputs']]==['A','B']
        assert [v['coverage_seconds'] for v in result['inputs']]==[1,2]
        assert json.loads(Path(result['trace_path']).read_text())['answer']==result['answer']
        runtime.preload()
        assert runtime.process is child
        argv=launch['argv']
        for key,value in [('--tp-size','1'),('--context-length','4096'),('--max-running-requests','1'),('--max-total-tokens','4096'),('--dtype','bfloat16')]:
            assert argv[argv.index(key)+1]==value
        override=json.loads(argv[argv.index('--json-model-override-args')+1])
        assert override['audio_config']=={'conv_chunksize':1,'max_source_positions':400,'keep':True}
        assert launch['pgid']==os.getpgrp()
        assert launch['env']['CUDA_VISIBLE_DEVICES']=='0' and launch['env']['HF_HUB_OFFLINE']=='1'
    finally:
        runtime.close()
    assert child.poll() is not None


@pytest.mark.parametrize('question', ['BAD','BIG','DIE'])
def test_invalid_response_and_server_death_poison_owned_runtime(local_moss,question):
    cfg,a,_,out=local_moss
    runtime=backend().MossMusicRuntime(cfg)
    try:
        with pytest.raises(Exception):
            runtime.analyze(dict(source_path=str(a),question=question,output_dir=str(out)))
        assert runtime.failed
    finally:
        runtime.close()


def test_invalid_audio_rejected_before_service_and_question_bounded(local_moss):
    cfg,a,b,out=local_moss
    runtime=backend().MossMusicRuntime(cfg)
    sf.write(b,np.zeros(30*16000+1),16000)
    with pytest.raises(ValueError,match='30'):
        runtime.analyze(dict(source_path=str(a),reference_path=str(b),question='music',output_dir=str(out)))
    sf.write(a,np.array([np.nan]),16000,subtype='FLOAT')
    with pytest.raises(ValueError,match='finite'):
        runtime.analyze(dict(source_path=str(a),question='music',output_dir=str(out)))
    assert runtime.process is None


def test_sglang_ready_timeout_and_startup_death(local_moss):
    cfg,a,_,out=local_moss
    for marker in ('fail-start','slow-start'):
        path=Path(cfg['checkpoint'])/marker
        path.touch()
        runtime=backend().MossMusicRuntime({**cfg,'startup_timeout':.2})
        try:
            with pytest.raises(Exception):runtime.preload()
            assert runtime.failed
        finally:runtime.close();path.unlink()


@pytest.mark.parametrize('mode', ['cancel','timeout','death'])
def test_real_jsonl_worker_cleans_child_group_and_recovers(local_moss,mode):
    from speech_agent.models.bootstrap import create_worker
    from speech_agent.models.clients import EngineError
    backend()
    cfg,a,_,out=local_moss
    cfg['timeout']=.5 if mode=='timeout' else 5
    worker=create_worker({'moss_music':cfg},'moss_music',out/'worker.log')
    try:
        worker.request(dict(op='load',config=cfg))
        launch=json.loads((Path(cfg['checkpoint'])/'launch.json').read_text())
        assert launch['pgid']==worker.process.pid
        question='DIE' if mode=='death' else 'SLOW'
        errors=[]
        def request():
            try:worker.request(dict(op='analyze',config=cfg,source_path=str(a),question=question,output_dir=str(out)))
            except EngineError as exc:errors.append(exc)
        thread=threading.Thread(target=request);thread.start()
        if mode=='cancel':
            deadline=time.monotonic()+2
            while not (Path(cfg['checkpoint'])/'payload.json').exists() and time.monotonic()<deadline:time.sleep(.01)
            worker.cancel()
        thread.join(8)
        assert not thread.is_alive() and errors
        assert not Path(f'/proc/{launch["pid"]}/stat').exists() or Path(f'/proc/{launch["pid"]}/stat').read_text().split()[2]=='Z'
        result=worker.request(dict(op='analyze',config=cfg,source_path=str(a),question='describe',output_dir=str(out)))
        assert result['completion_status']=='complete'
        assert json.loads((Path(cfg['checkpoint'])/'launch.json').read_text())['pid']!=launch['pid']
    finally:worker.close()


def test_only_exact_official_cudnn_pip_exception_is_allowed(tmp_path,monkeypatch):
    from speech_agent.installation import checks
    method=getattr(checks,'check_pip_consistency',None)
    assert callable(method), 'Scoped dependency audit is absent'
    line='torch 2.9.1 has requirement nvidia-cudnn-cu12==9.10.2.21; platform_system == "Linux" and platform_machine == "x86_64", but you have nvidia-cudnn-cu12 9.16.0.29.'
    monkeypatch.setattr(checks.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stdout=line+'\n',stderr=''))
    assert method(sys.executable,allow_moss_cudnn=True)==[line]
    with pytest.raises(RuntimeError):method(sys.executable)
    monkeypatch.setattr(checks.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stdout=line+'\nunrelated bad dependency\n',stderr=''))
    with pytest.raises(RuntimeError):method(sys.executable,allow_moss_cudnn=True)


def test_worker_reaps_survivor_after_leader_exit_without_touching_other_group(tmp_path):
    from speech_agent.models.clients import JsonlWorker
    script=tmp_path/'leader.py'
    pidfile=tmp_path/'child.pid'
    script.write_text('''import json,os,signal,subprocess,sys,time
child=subprocess.Popen([sys.executable,'-c','import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
open(sys.argv[1],'w').write(str(child.pid))
time.sleep(.1)
r=json.loads(sys.stdin.readline());print(json.dumps({'id':r['id'],'ok':True,'result':{}}),flush=True)
sys.exit(0)
''')
    import subprocess
    unrelated=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)
    worker=JsonlWorker([sys.executable,str(script),str(pidfile)],timeout=2)
    try:
        worker.request({})
        worker.process.wait(timeout=2)
        pid=int(pidfile.read_text())
        worker.close()
        assert not Path(f'/proc/{pid}/stat').exists() or Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z'
        assert unrelated.poll() is None
    finally:
        worker.close()
        if pidfile.exists():
            try:os.kill(int(pidfile.read_text()),signal.SIGKILL)
            except ProcessLookupError:pass
        unrelated.terminate();unrelated.wait(timeout=2)


def test_moss_installation_has_portable_pinned_dependencies_and_sources():
    from speech_agent.installation.checks import sources_lock
    from speech_agent.models.registry import get_model
    spec=get_model('moss_music').installation
    root=Path(__file__).resolve().parents[1]
    assert (root/spec.packages).is_file() and (root/spec.conda).is_file()
    rows=(root/spec.packages).read_text().splitlines()
    assert 'torch==2.9.1' in rows and 'nvidia-cudnn-cu12==9.16.0.29' in rows
    assert not any('file://' in row or '-e ' in row or row.startswith('sglang') for row in rows)
    lock=sources_lock()
    assert lock['sources']['moss_music']['commit']=='c28a945853c7fee357f55d976b8abce51874bd94'
    assert lock['sources']['moss_music_reference']['commit']=='ad107c7ddaa06de168a0dfbc18d3e1e6a40c0e5e'
    assert lock['weights']['moss_music']['revision']=='fce7f8304e96cc2d3398b8106456cbb2ecec3139'


def test_model_host_http_retains_completed_results_cancels_only_owned_jobs_and_recovers(local_moss):
    from speech_agent.models.bootstrap import create_worker
    from speech_agent.models.host import ModelHost
    from speech_agent.models.remote import http_call
    from test_model_services import endpoint,wait
    import uuid
    cfg,a,_,out=local_moss
    host=ModelHost('moss_music',{'moss_music':cfg},create_worker({'moss_music':cfg},'moss_music',out/'worker.log'))
    host.start()
    def submit(url,question):
        rid=uuid.uuid4().hex
        http_call(url,'test-token','POST','/requests',dict(request_id=rid,settings=host.settings,
            arguments=dict(op='analyze',source_path=str(a),output_dir=str(out),question=question)))
        return rid
    with endpoint(host) as url:
        first=submit(url,'describe')
        saved=wait(host,first)
        assert saved['status']=='completed'
        second=submit(url,'SLOW')
        wait(host,second,'running')
        third=submit(url,'queued')
        http_call(url,'test-token','POST',f'/requests/{third}/cancel')
        assert host.result(third)['status']=='cancelled' and host.status()['loaded']
        http_call(url,'test-token','POST',f'/requests/{second}/cancel')
        assert host.result(second)['status']=='cancelled'
        assert not host.status()['loaded']
        recovered=submit(url,'describe')
        result=wait(host,recovered)
        assert result['status']=='completed' and result['result']['metadata']['service']['load_count']==2
        assert http_call(url,'test-token','GET',f'/requests/{first}')==saved
        failed=submit(url,'DIE')
        assert wait(host,failed)['status']=='failed'
        recovered=submit(url,'describe')
        assert wait(host,recovered)['result']['metadata']['service']['load_count']==3
        assert host.result(first)==saved


def test_moss_installation_records_local_paths_revisions_and_scoped_audit(tmp_path,monkeypatch):
    from speech_agent.installation import executor
    method=getattr(executor,'moss_installation_record',None)
    assert callable(method), 'MOSS installation provenance record is absent'
    monkeypatch.setattr(executor,'check_pip_consistency',lambda *a,**k:['official cudnn override'])
    record=method(dict(checkpoint=str(tmp_path/'weights')),
        dict(python='/env/bin/python',repo='/runtime/sources/moss'),executor.sources_lock())
    assert record['checkpoint']==str(tmp_path/'weights')
    assert record['weights']['revision']=='fce7f8304e96cc2d3398b8106456cbb2ecec3139'
    assert record['source_commit']=='c28a945853c7fee357f55d976b8abce51874bd94'
    assert record['reference_source']['commit']=='ad107c7ddaa06de168a0dfbc18d3e1e6a40c0e5e'
    assert record['dependency_exceptions']==['official cudnn override']


def test_missing_tokenizer_assets_and_conflicting_checkpoint_metadata_are_rejected(local_moss):
    from speech_agent.models.moss_music.checks import asset_checks
    cfg,_,_,_=local_moss
    root=Path(cfg['checkpoint'])
    (root/'vocab.json').unlink()
    assert not asset_checks(cfg)[0]['ok']
    (root/'vocab.json').write_text('{}')
    metadata=root/'.cache/huggingface/download/config.json.metadata'
    metadata.parent.mkdir(parents=True)
    metadata.write_text('different-revision\n')
    assert not asset_checks(cfg)[0]['ok']


def test_occupied_port_is_not_adopted_or_terminated(local_moss):
    cfg,_,_,_=local_moss
    runtime=backend().MossMusicRuntime(cfg)
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1',cfg['internal_port']));occupied.listen()
        with pytest.raises(ValueError,match='occupied'):runtime.preload()
        assert runtime.process is None
        assert occupied.getsockname()[1]==cfg['internal_port']


@pytest.mark.parametrize('leader_exited', [False,True])
def test_close_waits_until_allocating_descendant_is_gone_at_return(tmp_path,leader_exited):
    from speech_agent.models.clients import JsonlWorker
    import subprocess
    child_code='import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); data=bytearray(256*1024*1024); print("ready",flush=True); time.sleep(60)'
    leader=tmp_path/'leader.py'
    leader.write_text('''import json,os,subprocess,sys
child=subprocess.Popen([sys.executable,'-c',sys.argv[1]],stdout=subprocess.PIPE,text=True)
assert child.stdout.readline().strip()=='ready'
r=json.loads(sys.stdin.readline());print(json.dumps({'id':r['id'],'ok':True,'result':{'child':child.pid}}),flush=True)
if r['exit']:sys.exit(0)
sys.stdin.read()
''')
    unrelated=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)
    worker=JsonlWorker([sys.executable,str(leader),child_code],timeout=5)
    pid=None
    try:
        pid=worker.request({'exit':leader_exited})['child']
        if leader_exited:worker.process.wait(timeout=2)
        worker.close()
        stat=Path(f'/proc/{pid}/stat')
        assert not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[0]=='Z', 'close returned while an owned child was still live'
        assert unrelated.poll() is None
    finally:
        worker.close()
        if pid is not None:
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass
        unrelated.terminate();unrelated.wait(timeout=2)


def test_failed_owned_cleanup_is_bounded_and_blocks_new_process_until_close_succeeds(tmp_path,monkeypatch):
    from speech_agent.models.clients import JsonlWorker,EngineError,EngineTimeout
    script=tmp_path/'worker.py'
    script.write_text('''import json,os,sys,time
for line in sys.stdin:
 r=json.loads(line);print(json.dumps({'id':r['id'],'ok':True,'result':{'pid':os.getpid()}}),flush=True)
''')
    worker=JsonlWorker([sys.executable,str(script)],timeout=2,cleanup_timeout=.05)
    try:
        old=worker.request({})['pid']
        real_killpg=os.killpg
        # Simulate SIGKILL not completing promptly (e.g. driver/kernel teardown).
        # Real owned processes remain; assertions inspect their actual lifetime.
        with monkeypatch.context() as patch:
            patch.setattr(os,'killpg',lambda pgid,sig:None if pgid==old else real_killpg(pgid,sig))
            started=time.monotonic()
            with pytest.raises(EngineTimeout,match='cleanup'):worker.close()
            assert time.monotonic()-started<1
            assert Path(f'/proc/{old}/stat').exists()
            with pytest.raises(EngineError,match='cleanup'):worker.request({})
            assert worker.process is None
        worker.close()
        assert not Path(f'/proc/{old}/stat').exists()
        assert worker.request({})['pid']!=old
    finally:worker.close()
