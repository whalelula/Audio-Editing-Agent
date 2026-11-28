"""Test the deployed Qwen request and response contract."""
import base64
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf


def selected(config):
    from speech_agent.perception.config import resolve_qwen
    return resolve_qwen(config)


def remote(**kwargs):
    return {'provider':'remote','remote':kwargs}


def wav(tmp_path,seconds=.2):
    path=tmp_path/'input.wav'
    sf.write(path,np.full(int(8000*seconds),1.25,dtype=np.float32),8000,subtype='FLOAT')
    return path


def response(text='hello',finish='stop'):
    return {'choices':[{'finish_reason':finish,'message':{'content':text}}]}


def test_default_remote_settings():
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


def test_remote_request_preserves_wav_and_ignores_proxy_and_keys(tmp_path,monkeypatch):
    from speech_agent.perception.transport import RemoteTransport
    path=wav(tmp_path);observed=[]
    def handler(request):
        observed.append(request)
        return httpx.Response(200,json=response())
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    monkeypatch.setenv('OPENAI_API_KEY','must-not-be-sent')
    assert client.text(path,'Transcribe')=='hello'
    request=observed[0];body=json.loads(request.content)
    assert 'authorization' not in request.headers
    assert body['model']=='Qwen3Omni-Instruct' and body['stream'] is False
    parts=body['messages'][0]['content']
    audio=next(p for p in parts if p['type']=='audio_url')['audio_url']['url']
    assert base64.b64decode(audio.split(',')[1])==path.read_bytes()
    assert str(path) not in request.content.decode()


@pytest.mark.parametrize('authenticated', [False, True])
def test_qwen_credentials_are_explicit_and_shared_by_both_routes(tmp_path, monkeypatch, caplog, authenticated):
    from speech_agent.configuration.loader import load_settings
    from speech_agent.perception.transport import RemoteTransport

    caplog.set_level('DEBUG')
    variable = 'CUSTOM_QWEN_KEY'
    key = 'test-qwen-bearer'
    monkeypatch.setenv(variable, key)
    monkeypatch.setenv('OPENAI_API_KEY', 'unrelated-test-key')
    settings = remote(api_key_env=variable) if authenticated else remote()
    path = tmp_path/'config.json'
    path.write_text(json.dumps({'qwen': settings}))
    config = selected(load_settings(path, required_engines=())['qwen'])
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path, request.headers.get('Authorization')))
        assert key.encode() not in request.content
        if request.method == 'GET':
            return httpx.Response(200, json={'data': [{'id': config['model']}]})
        return httpx.Response(200, json=response('hello'))

    client = RemoteTransport(config, transport=httpx.MockTransport(handler))
    assert client.check_connection()['ready']
    assert client.text(wav(tmp_path), 'Transcribe') == 'hello'
    header = 'Bearer ' + key if authenticated else None
    assert calls == [('GET', '/v1/models', header), ('POST', '/v1/chat/completions', header)]
    assert key not in json.dumps(config) and key not in caplog.text


@pytest.mark.parametrize('operation', ['models', 'chat'])
def test_qwen_missing_key_fails_before_network(monkeypatch, tmp_path, operation):
    from speech_agent.perception.errors import PerceptionError
    from speech_agent.perception.transport import RemoteTransport

    name = 'MISSING_QWEN_API_KEY'
    monkeypatch.delenv(name, raising=False)
    transport = httpx.MockTransport(lambda req: pytest.fail('Unexpected Qwen HTTP call'))
    client = RemoteTransport(selected(remote(api_key_env=name)), transport=transport)
    with pytest.raises(PerceptionError, match=name):
        if operation == 'models':
            client.check_connection()
        else:
            client.text(wav(tmp_path), 'Listen')


@pytest.mark.parametrize('operation', ['models', 'chat'])
def test_qwen_api_error_cannot_echo_key(monkeypatch, tmp_path, caplog, operation):
    import traceback
    from speech_agent.perception.errors import PerceptionError
    from speech_agent.perception.transport import RemoteTransport

    name = 'CUSTOM_QWEN_KEY'
    caplog.set_level('DEBUG')
    key = 'test-qwen-error-token'
    monkeypatch.setenv(name, key)
    def handler(request):
        return httpx.Response(401, text='Rejected ' + request.headers['Authorization'])
    client = RemoteTransport(selected(remote(api_key_env=name)), transport=httpx.MockTransport(handler))
    with pytest.raises(PerceptionError, match='401') as error:
        if operation == 'models':
            client.check_connection()
        else:
            client.text(wav(tmp_path), 'Listen')
    assert key not in ''.join(traceback.format_exception(error.value))
    assert key not in caplog.text


@pytest.mark.parametrize('result',[response('x','length'),response(''),{'choices':[]},response('x','tool_calls')])
def test_remote_rejects_incomplete_results(tmp_path,result):
    from speech_agent.perception.transport import RemoteTransport
    from speech_agent.perception.qwen import PerceptionError
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(lambda r:httpx.Response(200,json=result)))
    with pytest.raises(PerceptionError):client.text(wav(tmp_path),'transcribe')


def test_remote_json_repair_is_text_only_and_once(tmp_path):
    from speech_agent.perception.transport import RemoteTransport
    calls=[]
    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200,json=response('{"status":' if len(calls)==1 else '{"status":"uncertain"}'))
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    assert client.json(wav(tmp_path),'judge')=={'status':'uncertain'}
    assert len(calls)==2 and 'audio_url' not in json.dumps(calls[1])


def test_remote_extracts_fenced_verdict_without_a_second_request(tmp_path):
    from speech_agent.perception.transport import RemoteTransport

    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(200, json=response('[result]\n```json\n{"status":"uncertain"}\n```'))

    client = RemoteTransport(selected({}), transport=httpx.MockTransport(handle))
    assert client.json(wav(tmp_path), 'judge') == {'status': 'uncertain'}
    assert len(calls) == 1


def test_remote_http_error_not_retried_or_repaired(tmp_path):
    from speech_agent.perception.transport import RemoteTransport
    from speech_agent.perception.qwen import PerceptionError
    calls=[]
    def handler(request):
        calls.append(request);return httpx.Response(400,json={'error':'maximum context length 8192'})
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    with pytest.raises(PerceptionError,match='8192'):client.json(wav(tmp_path),'judge')
    assert len(calls)==1


def test_paired_window_uses_actual_upload_duration(tmp_path,monkeypatch):
    from speech_agent.perception.qwen import QwenPerception
    client=QwenPerception(remote())
    durations=[]
    def judge(path,prompt):
        durations.append(sf.info(path).duration)
        return dict(status='pass',instruction_satisfied=True,unintended_changes=[],evidence=[],suggested_correction=None)
    monkeypatch.setattr(client.transport,'json',judge)
    path=wav(tmp_path,seconds=65)
    result=client.review(path, 'Keep unchanged', reference_path=path)
    assert result['status']=='pass' and result['coverage_seconds']==65
    assert len(durations)==3 and max(durations)<=60


def test_connection_check_rejects_wrong_model_without_audio():
    from speech_agent.perception.transport import RemoteTransport
    from speech_agent.perception.qwen import PerceptionError
    calls=[]
    def handler(request):
        calls.append(request);return httpx.Response(200,json={'data':[{'id':'wrong-model'}]})
    client=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    with pytest.raises(PerceptionError,match='not advertised'):client.check_connection()
    assert len(calls)==1 and calls[0].method=='GET'


def test_real_worker_exercises_all_remote_methods(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    import threading
    from speech_agent.perception.process import BoundedQwenPerception
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.headers.get('Authorization') != 'Bearer worker-test-key':
                self.send_error(401)
                return
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append(body)
            prompt=body['messages'][0]['content'][0]['text']
            if 'Answer the following question' in prompt:text='A voice.'
            elif 'Transcribe every' in prompt:text='hello'
            else:text=json.dumps(dict(status='pass',instruction_satisfied=True,unintended_changes=[],evidence=['heard'],suggested_correction=None))
            raw=json.dumps(response(text)).encode()
            self.send_response(200);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    monkeypatch.setenv('WORKER_TEST_QWEN_KEY', 'worker-test-key')
    cfg=remote(base_url=f'http://127.0.0.1:{server.server_port}/v1', api_key_env='WORKER_TEST_QWEN_KEY')
    cfg.update(worker_log=str(tmp_path/'qwen.log'),total_timeout_seconds=10)
    client=BoundedQwenPerception(cfg);path=wav(tmp_path)
    try:
        observed=client.listen(path,'Describe speech')
        assert observed['provider']=='remote' and observed['model']=='Qwen3Omni-Instruct'
        assert observed['answer']=='A voice.'
        assert client.transcribe(path)=='hello'
        assert client.review(path, 'Keep unchanged', reference_path=path)['status']=='pass'
        assert client.review(path,'Say hello')['status']=='pass'
        assert len(calls)==4 and all(c['model']=='Qwen3Omni-Instruct' for c in calls)
    finally:
        client.close();server.shutdown();server.server_close();thread.join(timeout=2)
    assert client._worker.process is None


def test_remote_bad_judgment_schema_is_not_repaired(tmp_path):
    from speech_agent.perception.qwen import QwenPerception
    from speech_agent.perception.transport import RemoteTransport
    calls=[]
    def handler(request):
        calls.append(request);return httpx.Response(200,json=response('{"status":"pass"}'))
    client=QwenPerception(remote())
    client.transport=RemoteTransport(selected({}),transport=httpx.MockTransport(handler))
    path=wav(tmp_path)
    assert client.review(path, 'same', reference_path=path)['status']=='judge_error'
    assert len(calls)==1


def test_agent_settings_accept_only_deployed_qwen(tmp_path, monkeypatch):
    from speech_agent.configuration import loader as config

    root = tmp_path / 'root'
    (root / 'config').mkdir(parents=True)
    (root / 'config/default.json').write_text(json.dumps({'qwen': {}}))
    monkeypatch.setattr(config, 'V1', root)
    cfg = config.load_settings(required_engines=())
    assert 'cloud' not in cfg['qwen']
    assert selected(cfg['qwen'])['model'] == 'Qwen3Omni-Instruct'
    override = tmp_path / 'override.json'
    for qwen in ({'provider': 'cloud'}, {'cloud': {'base_url': 'https://cloud.invalid/v1'}}):
        override.write_text(json.dumps({'qwen': qwen}))
        with pytest.raises(ValueError, match=r'qwen\.(provider|cloud)'):
            config.load_settings(override)
