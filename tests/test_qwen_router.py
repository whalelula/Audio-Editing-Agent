"""Provider boundaries must not silently route remote tasks to the cloud."""
import base64
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf


def selected(config):
    from speech_agent.qwen_config import resolve_qwen
    return resolve_qwen(config)


def remote(**kwargs):
    return {'provider':'remote','remote':kwargs}


def wav(tmp_path,seconds=.2):
    path=tmp_path/'input.wav'
    sf.write(path,np.full(int(8000*seconds),1.25,dtype=np.float32),8000,subtype='FLOAT')
    return path


def response(text='hello',finish='stop'):
    return {'choices':[{'finish_reason':finish,'message':{'content':text}}]}


def test_default_remote_isolated_from_cloud_environment(monkeypatch):
    monkeypatch.setenv('DASHSCOPE_BASE_URL','https://cloud.example/v1')
    monkeypatch.setenv('QWEN_MM_API_OMNI_MODEL','cloud-model')
    cfg=selected({})
    assert cfg['provider']=='remote'
    assert cfg['base_url']=='http://127.0.0.1:18001/v1'
    assert cfg['model']=='Qwen3Omni-Instruct'
    assert cfg['timeout_seconds']==300 and cfg['total_timeout_seconds']==600
    assert cfg['max_request_audio_seconds']==60


@pytest.mark.parametrize('config',[{'provider':'unknown'},{'model':'old-model'},
    {'base_url':'http://old/v1'},{'api_key_file':'old-key'},{'api_key_env':'OLD_KEY'}])
def test_unknown_and_obsolete_provider_settings_fail(config):
    with pytest.raises(ValueError):selected(config)


def test_remote_does_not_read_cloud_key(tmp_path,monkeypatch):
    from speech_agent.config import load_credentials
    key=tmp_path/'bad-key';key.write_text('not a valid token')
    monkeypatch.delenv('UNUSED_CLOUD_KEY',raising=False)
    cfg={'qwen':{'provider':'remote','cloud':{'api_key_env':'UNUSED_CLOUD_KEY','api_key_file':str(key)}}}
    assert load_credentials(cfg)=={}


def test_cloud_credential_loading_and_redaction(tmp_path,monkeypatch):
    from speech_agent.config import load_credentials
    from speech_agent.engines.errors import redact_secrets
    key=tmp_path/'key';key.write_text('private-nested-cloud-key')
    monkeypatch.delenv('NESTED_CLOUD_KEY',raising=False)
    cfg={'qwen':{'provider':'cloud','cloud':{'api_key_env':'NESTED_CLOUD_KEY','api_key_file':str(key)}}}
    assert load_credentials(cfg)=={'qwen':True}
    assert redact_secrets('private-nested-cloud-key',cfg)=='[REDACTED]'


def test_remote_request_preserves_wav_and_ignores_proxy_and_keys(tmp_path,monkeypatch):
    from speech_agent.qwen_transport import RemoteTransport
    path=wav(tmp_path);observed=[]
    def handler(request):
        observed.append(request)
        return httpx.Response(200,json=response())
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    monkeypatch.setenv('DASHSCOPE_API_KEY','must-not-be-sent')
    assert client.text(path,'Transcribe')=='hello'
    request=observed[0];body=json.loads(request.content)
    assert 'authorization' not in request.headers
    assert body['model']=='Qwen3Omni-Instruct' and body['stream'] is False
    parts=body['messages'][0]['content']
    audio=next(p for p in parts if p['type']=='audio_url')['audio_url']['url']
    assert base64.b64decode(audio.split(',')[1])==path.read_bytes()
    assert str(path) not in request.content.decode()


@pytest.mark.parametrize('result',[response('x','length'),response(''),{'choices':[]},response('x','tool_calls')])
def test_remote_rejects_incomplete_results(tmp_path,result):
    from speech_agent.qwen_transport import RemoteTransport
    from speech_agent.perception import PerceptionError
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(lambda r:httpx.Response(200,json=result)))
    with pytest.raises(PerceptionError):client.text(wav(tmp_path),'transcribe')


def test_remote_json_repair_is_text_only_and_once(tmp_path):
    from speech_agent.qwen_transport import RemoteTransport
    calls=[]
    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200,json=response('{"status":' if len(calls)==1 else '{"status":"uncertain"}'))
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    assert client.json(wav(tmp_path),'judge')=={'status':'uncertain'}
    assert len(calls)==2 and 'audio_url' not in json.dumps(calls[1])


def test_remote_http_error_not_retried_or_repaired(tmp_path):
    from speech_agent.qwen_transport import RemoteTransport
    from speech_agent.perception import PerceptionError
    calls=[]
    def handler(request):
        calls.append(request);return httpx.Response(400,json={'error':'maximum context length 8192'})
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    with pytest.raises(PerceptionError,match='8192'):client.json(wav(tmp_path),'judge')
    assert len(calls)==1


def test_paired_window_uses_actual_upload_duration(tmp_path,monkeypatch):
    from speech_agent.perception import QwenPerception
    client=QwenPerception(remote())
    durations=[]
    def judge(path,prompt):
        durations.append(sf.info(path).duration)
        return dict(status='pass',instruction_satisfied=True,unintended_changes=[],evidence=[],suggested_correction=None)
    monkeypatch.setattr(client.transport,'json',judge)
    path=wav(tmp_path,seconds=65)
    result=client.judge(path,path,'Keep unchanged')
    assert result['status']=='pass' and result['coverage_seconds']==65
    assert len(durations)==3 and max(durations)<=60


def test_tts_reference_plus_candidate_budget_not_each_individually(tmp_path,monkeypatch):
    from speech_agent.perception import QwenPerception
    client=QwenPerception(remote())
    def forbidden(*args):raise AssertionError('Over-budget TTS must not be submitted')
    monkeypatch.setattr(client.transport,'json',forbidden)
    path=wav(tmp_path,seconds=30)
    result=client.judge_generation(path,'Say hello',reference_path=path,target_text='hello')
    assert result['status']=='uncertain' and result['coverage_seconds']==0


def test_unavailable_remote_stops_before_project_creation(tmp_path,monkeypatch):
    from argparse import Namespace
    from speech_agent import cli
    from speech_agent.perception import PerceptionError
    monkeypatch.setattr(cli,'load_credentials',lambda c:{'deepseek':True})
    monkeypatch.setattr(cli,'verify_runtime',lambda c:None)
    def unavailable(c):raise PerceptionError('SSH tunnel is unavailable')
    monkeypatch.setattr(cli,'check_qwen_connection',unavailable,raising=False)
    args=Namespace(audio=None,instruction='Say hello',output_dir=tmp_path/'never-created')
    with pytest.raises(PerceptionError,match='SSH tunnel'):
        cli.run_task(args,{'qwen':{},'deepseek':{}})
    assert not args.output_dir.exists()


def test_connection_check_rejects_wrong_model_without_audio():
    from speech_agent.qwen_transport import RemoteTransport
    from speech_agent.perception import PerceptionError
    calls=[]
    def handler(request):
        calls.append(request);return httpx.Response(200,json={'data':[{'id':'wrong-model'}]})
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    with pytest.raises(PerceptionError,match='not advertised'):client.check_connection()
    assert len(calls)==1 and calls[0].method=='GET'


def test_real_worker_exercises_all_remote_methods(tmp_path):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    import threading
    from speech_agent.perception_process import BoundedQwenPerception
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append(body)
            prompt=body['messages'][0]['content'][0]['text']
            if 'JSON schema:' in prompt:
                text=json.dumps({'summary':'A voice.','mixture':False,'sources':[],
                    'overlaps':[],'uncertainties':[],'task_relevance':'A voice is present.'})
            elif 'Transcribe every' in prompt:text='hello'
            else:text=json.dumps(dict(status='pass',instruction_satisfied=True,unintended_changes=[],evidence=['heard'],suggested_correction=None))
            raw=json.dumps(response(text)).encode()
            self.send_response(200);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    cfg=remote(base_url=f'http://127.0.0.1:{server.server_port}/v1')
    cfg.update(worker_log=str(tmp_path/'qwen.log'),total_timeout_seconds=10)
    client=BoundedQwenPerception(cfg);path=wav(tmp_path)
    try:
        profile=client.describe(path,'Describe speech')
        assert profile['provider']=='remote' and profile['model']=='Qwen3Omni-Instruct'
        assert client.transcribe(path)=='hello'
        assert client.judge(path,path,'Keep unchanged')['status']=='pass'
        assert client.judge_generation(path,'Say hello',target_text='hello')['status']=='pass'
        assert len(calls)==4 and all(c['model']=='Qwen3Omni-Instruct' for c in calls)
    finally:
        client.close();server.shutdown();server.server_close();thread.join(timeout=2)
    assert client._worker.process is None


def test_invalid_initial_json_never_starts_format_repair(tmp_path,monkeypatch):
    from speech_agent.perception import QwenPerception,PerceptionError
    from speech_agent.qwen_transport import RemoteTransport
    calls=[]
    def handler(request):
        calls.append(request);return httpx.Response(200,json=response('not JSON'))
    client=QwenPerception(remote())
    client.transport=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    with pytest.raises(PerceptionError,match='Invalid audio profile'):client.describe(wav(tmp_path))
    assert len(calls)==1


def test_remote_bad_judgment_schema_is_not_repaired(tmp_path):
    from speech_agent.perception import QwenPerception
    from speech_agent.qwen_transport import RemoteTransport
    calls=[]
    def handler(request):
        calls.append(request);return httpx.Response(200,json=response('{"status":"pass"}'))
    client=QwenPerception(remote())
    client.transport=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    path=wav(tmp_path)
    assert client.judge(path,path,'same')['status']=='judge_error'
    assert len(calls)==1


def test_cloud_endpoint_environment_cannot_override_remote_in_loaded_settings(tmp_path,monkeypatch):
    from speech_agent import config
    root=tmp_path/'root';(root/'config').mkdir(parents=True)
    (root/'config/default.json').write_text(json.dumps({'qwen':{}}))
    (root/'config/local.json').write_text(json.dumps({'qwen':{'cloud':{'api_key_file':'${MISSING_UNUSED_QWEN_KEY}/token'}}}))
    monkeypatch.setattr(config,'V1',root)
    monkeypatch.setenv('DASHSCOPE_BASE_URL','https://cloud-env.invalid/v1')
    monkeypatch.setenv('QWEN_MM_API_OMNI_MODEL','cloud-env-model')
    monkeypatch.delenv('MISSING_UNUSED_QWEN_KEY',raising=False)
    cfg=config.load_settings()
    assert selected(cfg['qwen'])['model']=='Qwen3Omni-Instruct'
    assert 'qwen' not in config.load_credentials(cfg)
    cfg['qwen']['provider']='cloud'
    assert selected(cfg['qwen'])['base_url']=='https://cloud-env.invalid/v1'


@pytest.mark.parametrize('method',['describe','transcribe'])
def test_public_cloud_text_errors_redact_custom_credentials(tmp_path,monkeypatch,method):
    from speech_agent.perception import QwenPerception,PerceptionError
    monkeypatch.setenv('CLOUD_BOUNDARY_KEY','test-private-cloud-boundary-secret')
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle',
        lambda args:[{'type':'text','text':'Error: upstream echoed test-private-cloud-boundary-secret'}])
    client=QwenPerception({'provider':'cloud','cloud':{'api_key_env':'CLOUD_BOUNDARY_KEY'}})
    with pytest.raises(PerceptionError) as caught:getattr(client,method)(wav(tmp_path))
    assert 'test-private-cloud-boundary-secret' not in str(caught.value)
    assert '[REDACTED]' in str(caught.value)


def test_disabled_inactive_cloud_does_not_block_remote_worker(monkeypatch):
    from speech_agent.perception_process import BoundedQwenPerception
    client=BoundedQwenPerception({'provider':'remote','cloud':None})
    try:assert client.selected['model']=='Qwen3Omni-Instruct'
    finally:client.close()
