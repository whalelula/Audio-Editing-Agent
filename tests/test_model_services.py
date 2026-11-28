"""Exercise lifecycle with a real child process, without loading GPU weights."""
import sys
import time
import uuid
import json
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from speech_agent.models import JsonlWorker


def host(tmp_path, timeout=3, engine='sam'):
    from speech_agent.models.host import ModelHost
    script = tmp_path / 'model.py'
    script.write_text('''import json, os, sys, time
from pathlib import Path
loads = 0
for line in sys.stdin:
    req = json.loads(line)
    if req['op'] == 'load':
        control=Path(__file__).with_name('load-control.json')
        settings=json.loads(control.read_text()) if control.exists() else {}
        time.sleep(settings.get('delay',0))
        if settings.get('fail'):
            print(json.dumps({'id':req['id'],'ok':False,'error':'load failed'}),flush=True)
            continue
        loads += 1
    if req.get('description', req.get('instruction')) == 'slow': time.sleep(10)
    if req.get('description', req.get('instruction')) == 'crash': sys.exit(1)
    result = {'pid': os.getpid(), 'loads': loads, 'metadata': {},
              'config': req.get('config'), 'deepseek': req.get('deepseek')}
    print(json.dumps({'id': req['id'], 'ok': True, 'result': result}), flush=True)
''')
    cfg = {engine: {'checkpoint': 'fixture', 'timeout': timeout}}
    worker = JsonlWorker([sys.executable, str(script)], timeout=timeout, log_path=tmp_path/'worker.log')
    h = ModelHost(engine, cfg, worker)
    h.start()
    return h


def payload(h, description='speech'):
    return {'request_id': uuid.uuid4().hex, 'settings': h.settings,
            'arguments': {'op': 'separate', 'source_path': '/input.wav',
                          'output_dir': '/output', 'description': description, 'seed': 0}}


def wait(h, rid, state=None):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = h.result(rid)
        if result['status'] == state or (state is None and result['status'] in {'completed','failed','cancelled'}):
            return result
        time.sleep(.01)
    pytest.fail(f'request did not finish: {h.result(rid)}')


def test_preload_and_two_requests_reuse_one_process(tmp_path):
    h = host(tmp_path)
    try:
        assert h.status()['loaded']
        results = []
        for _ in range(2):
            req = payload(h)
            h.submit(req)
            results.append(wait(h, req['request_id'])['result'])
        assert results[0]['pid'] == results[1]['pid']
        assert results[0]['loads'] == results[1]['loads'] == 1
        assert h.status()['load_count'] == 1
        assert results[1]['metadata']['service']['request_id'] == req['request_id']
    finally:
        process = h.worker.process
        h.close()
    assert process.poll() is not None


def test_cancel_active_reloads_only_on_next_request(tmp_path):
    h = host(tmp_path)
    try:
        pid = h.worker.process.pid
        req = payload(h, 'slow'); h.submit(req)
        wait(h, req['request_id'], 'running')
        h.cancel(req['request_id'])
        assert wait(h, req['request_id'])['status'] == 'cancelled'
        assert not h.status()['loaded']
        req = payload(h); h.submit(req)
        result = wait(h, req['request_id'])
        assert result['result']['pid'] != pid
        assert h.status()['load_count'] == 2
    finally:
        h.close()


def test_cancel_queued_does_not_interrupt_active(tmp_path):
    h = host(tmp_path)
    try:
        first = payload(h, 'slow'); h.submit(first)
        wait(h, first['request_id'], 'running')
        pid = h.worker.process.pid
        second = payload(h); h.submit(second)
        h.cancel(second['request_id'])
        assert h.result(second['request_id'])['status'] == 'cancelled'
        assert h.worker.process.pid == pid and h.worker.process.poll() is None
        assert h.result(first['request_id'])['status'] == 'running'
    finally:
        h.close()


@pytest.mark.parametrize('description', ['slow', 'crash'])
def test_timeout_or_crash_no_retry_and_next_request_recovers(tmp_path, description):
    h = host(tmp_path, timeout=.2)
    try:
        req = payload(h, description); h.submit(req)
        assert wait(h, req['request_id'])['status'] == 'failed'
        assert h.status()['load_count'] == 1
        req = payload(h); h.submit(req)
        assert wait(h, req['request_id'])['status'] == 'completed'
        assert h.status()['load_count'] == 2
    finally:
        h.close()


def test_mismatched_settings_and_illegal_operation_rejected(tmp_path):
    h = host(tmp_path)
    try:
        req = payload(h); req['settings'] = {'checkpoint': 'other'}
        with pytest.raises(ValueError, match='configuration'): h.submit(req)
        req = payload(h); req['arguments']['op'] = 'edit'
        with pytest.raises(ValueError, match='operation'): h.submit(req)
        assert h.status()['load_count'] == 1
    finally:
        h.close()


def test_completed_cancel_cannot_kill_next_request(tmp_path):
    h = host(tmp_path)
    try:
        first = payload(h); h.submit(first); wait(h, first['request_id'])
        second = payload(h, 'slow'); h.submit(second)
        wait(h, second['request_id'], 'running')
        pid = h.worker.process.pid
        h.cancel(first['request_id'])
        assert h.worker.process.pid == pid and h.worker.process.poll() is None
        assert h.result(second['request_id'])['status'] == 'running'
    finally:
        h.close()


@contextmanager
def endpoint(h):
    from speech_agent.models.service_http import make_server
    server = make_server(h, 'test-token', ('127.0.0.1', 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}'
    finally:
        server.shutdown(); server.server_close(); thread.join(); h.close()


def test_http_requires_token_and_reuses_service_after_client_close(tmp_path):
    import httpx
    from speech_agent.models.remote import RemoteWorker
    h = host(tmp_path)
    with endpoint(h) as url:
        assert httpx.get(url+'/health', trust_env=False).status_code == 401
        config = dict(h.config, model_services={'state_dir': str(tmp_path)})
        config['sam'] = dict(config['sam'], service_url=url)
        (tmp_path/'sam.json').write_text(json.dumps({'url':url, 'token':'test-token'}))
        results=[]
        for _ in range(2):
            client = RemoteWorker(config, 'sam')
            args = payload(h)['arguments']
            results.append(client.request(args))
            client.close()
        assert results[0]['pid'] == results[1]['pid']
        assert h.status()['load_count'] == 1


@pytest.mark.parametrize('engine', ['sam', 'auk', 'stable_audio', 'ace_step'])
def test_manager_uses_service_configuration_without_client_pe_key(tmp_path, monkeypatch, engine):
    import soundfile as sf
    from speech_agent.models import EngineManager
    monkeypatch.delenv('CLIENT_PE_KEY', raising=False)
    source = tmp_path / 'input.wav'
    sf.write(source, [.1] * 2400, 24000)
    h = host(tmp_path, engine=engine)
    h.config['deepseek'] = {'api_key_env': 'SERVICE_PE_KEY'}
    with endpoint(h) as url:
        config = {engine: dict(h.config[engine], service_url=url),
                  'deepseek': {'api_key_env': 'CLIENT_PE_KEY'},
                  'model_services': {'state_dir': str(tmp_path)}}
        (tmp_path/f'{engine}.json').write_text(json.dumps({'url': url, 'token': 'test-token'}))
        manager = EngineManager(config)
        try:
            if engine == 'sam':
                result = manager.separate(source, 'speech', tmp_path)
            elif engine == 'auk':
                result = manager.edit(source, 'Say goodbye', tmp_path, transcript='hello')
            elif engine == 'stable_audio':
                result = manager.stable_audio(None, 'rain', tmp_path,
                                             operation='text_to_audio', target_duration=1)
            else:
                result = manager.ace_step(None, 'piano', tmp_path,
                                          operation='text2music', target_duration=10)
            assert result['config'] == h.config[engine]
            if engine != 'sam':
                assert result['deepseek'] == {'api_key_env': 'SERVICE_PE_KEY'}
            assert all(not ({'config', 'deepseek'} & job['arguments'].keys()) for job in h.jobs.values())
        finally:
            manager.close()


def test_http_cancel_only_this_client_request(tmp_path):
    from speech_agent.models.remote import RemoteWorker
    h = host(tmp_path)
    with endpoint(h) as url:
        config = dict(h.config, model_services={'state_dir': str(tmp_path)})
        config['sam'] = dict(config['sam'], service_url=url)
        (tmp_path/'sam.json').write_text(json.dumps({'url':url, 'token':'test-token'}))
        client = RemoteWorker(config, 'sam')
        failures=[]
        def invoke():
            try: client.request(payload(h, 'slow')['arguments'])
            except Exception as exc: failures.append(str(exc))
        thread = threading.Thread(target=invoke); thread.start()
        deadline=time.monotonic()+3
        while not h.status()['busy'] and time.monotonic()<deadline: time.sleep(.01)
        assert h.status()['busy']
        client.cancel(); thread.join(timeout=4)
        assert not thread.is_alive() and failures
        assert not h.status()['loaded']
        other = RemoteWorker(config, 'sam')
        assert other.request(payload(h)['arguments'])['loads'] == 1
        other.close()


def test_urls_are_local_and_state_paths_are_portable(tmp_path):
    from speech_agent.models.remote import service_url, state_dir
    assert service_url({}, 'sam') == 'http://127.0.0.1:18002'
    assert state_dir({'dsh': {'runtime_dir': str(tmp_path)}}) == tmp_path/'model-services'
    for url in ('http://example.com:80', 'https://127.0.0.1:1', 'http://user:pw@127.0.0.1:1',
                'http://127.0.0.1:1/path', 'http://127.0.0.1:1/?secret=1'):
        with pytest.raises(ValueError): service_url({'sam':{'service_url':url}}, 'sam')


def test_bad_request_preserves_original_error_without_retry(tmp_path):
    from speech_agent.models.remote import RemoteWorker
    h=host(tmp_path)
    with endpoint(h) as url:
        cfg=dict(h.config,model_services={'state_dir':str(tmp_path)})
        cfg['sam']=dict(cfg['sam'],service_url=url)
        (tmp_path/'sam.json').write_text(json.dumps({'url':url,'token':'test-token'}))
        client=RemoteWorker(cfg,'sam')
        with pytest.raises(Exception,match='Unsupported operation'):
            client.request({'op':'wrong'})
        assert not h.jobs


def test_reload_failure_does_not_permanently_disable_service(tmp_path):
    h=host(tmp_path)
    try:
        h.worker.close()
        control=tmp_path/'load-control.json';control.write_text(json.dumps({'fail':True}))
        req=payload(h);h.submit(req)
        assert wait(h,req['request_id'])['status']=='failed'
        assert h.status()['phase']=='unloaded'
        assert h.worker.process is None
        control.write_text('{}')
        req=payload(h);h.submit(req)
        assert wait(h,req['request_id'])['status']=='completed'
    finally:h.close()


def test_client_can_queue_during_recovery_loading(tmp_path):
    from speech_agent.models.remote import RemoteWorker,check_service
    h=host(tmp_path)
    with endpoint(h) as url:
        cfg=dict(h.config,model_services={'state_dir':str(tmp_path)})
        cfg['sam']=dict(cfg['sam'],service_url=url)
        (tmp_path/'sam.json').write_text(json.dumps({'url':url,'token':'test-token'}))
        h.worker.close()
        (tmp_path/'load-control.json').write_text(json.dumps({'delay':.5}))
        req=payload(h);h.submit(req)
        deadline=time.monotonic()+2
        while h.status()['phase']!='loading' and time.monotonic()<deadline:time.sleep(.01)
        assert check_service(cfg,'sam')['phase']=='loading'
        client=RemoteWorker(cfg,'sam')
        assert client.request(payload(h)['arguments'])['loads']==1
        assert h.status()['load_count']==2


def test_slow_cancel_keeps_only_its_slot_owned_and_http_available(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from speech_agent.models.artifact_client import ArtifactClient
    from speech_agent.models.host import ModelHost

    entered = [threading.Event(), threading.Event()]
    finished = [threading.Event(), threading.Event()]
    cleanup_entered, cleanup_release = threading.Event(), threading.Event()

    class Worker:
        def __init__(self, index):
            self.index = index
            self.env = {}
            self.process = SimpleNamespace(pid=101 + index, poll=lambda: None)

        def request(self, request, **kwargs):
            if request['op'] != 'load':
                entered[self.index].set()
                assert finished[self.index].wait(15)
            return {'pid': self.process.pid}

        def cancel(self):
            assert self.index == 0, 'unrelated worker must not be cancelled'
            cleanup_entered.set()
            finished[0].set()
            assert cleanup_release.wait(15)
            self.process = None

        def close(self):
            self.process = None

    cfg = {'sam': {'checkpoint': 'fixture'}, 'model_services': {
        'artifact_root': str(tmp_path / 'artifacts'),
        'deployment_id': 'cancel-fixture', 'code_snapshot_id': 'fixture'}}
    workers = [Worker(0), Worker(1)]
    h = ModelHost('sam', cfg, workers[0], replicas=[(workers[1], cfg)])
    h.start()
    with endpoint(h) as url, ThreadPoolExecutor(max_workers=3) as pool:
        client = object.__new__(ArtifactClient)
        client.service, client.token = {'url': url}, 'test-token'
        contract = client.call('GET', '/health')['contract']
        first, second = payload(h), payload(h)
        for request in (first, second):
            request['contract'] = contract
            del request['settings']
            del request['arguments']['output_dir']
            request['arguments']['source_path'] = None
        client.call('POST', '/requests', first)
        assert entered[0].wait(3)
        client.call('POST', '/requests', second)
        assert entered[1].wait(3)
        cancelling = pool.submit(client.call, 'POST', '/requests/' + first['request_id'] + '/cancel')
        try:
            assert cleanup_entered.wait(3)
            health = pool.submit(client.call, 'GET', '/health')
            result = pool.submit(client.call, 'GET', '/requests/' + second['request_id'])
            assert health.result(timeout=2)['slots'][0]['active_request'] == first['request_id']
            assert result.result(timeout=2)['status'] == 'running'
            assert not cancelling.done()
            finished[1].set()
            assert wait(h, second['request_id'])['status'] == 'completed'
            third = dict(second, request_id=uuid.uuid4().hex)
            assert client.call('POST', '/requests', third)['request_id'] == third['request_id']
            third_result = wait(h, third['request_id'])
            assert third_result['status'] == 'completed'
            assert third_result['result']['metadata']['service']['slot'] == 1
            assert h.status()['slots'][0]['active_request'] == first['request_id']
        finally:
            cleanup_release.set()
            finished[1].set()
        assert cancelling.result(timeout=3)['status'] == 'cancelled'
        assert client.call('GET', '/requests/' + second['request_id'])['status'] == 'completed'


@pytest.mark.parametrize('source, expected_error, keep_process', [
    ('malformed', 'Invalid MOSS segment', True),
    ('gpu_fault', 'CUDA error: device-side assert triggered', False),
])
def test_moss_transcription_failure_and_next_request(tmp_path, source, expected_error, keep_process):
    from speech_agent.models.host import ModelHost

    # Keep the production parser, worker protocol and host. Only model inference is stubbed.
    command = """from speech_agent.models.moss_transcribe.runtime import MossTranscribeRuntime, parse_segments
from speech_agent.models.worker import main

def transcribe(self, req):
    if req['source_path'] == 'gpu_fault':
        raise RuntimeError('CUDA error: device-side assert triggered')
    return {'segments': parse_segments(req['source_path'], 2)}

MossTranscribeRuntime.preload = lambda self: None
MossTranscribeRuntime.transcribe = transcribe
main()
"""
    cfg = {'moss_transcribe': {'checkpoint': 'fixture'}}
    worker = JsonlWorker([sys.executable, '-c', command, 'moss_transcribe'], log_path=tmp_path/'worker.log')
    service = ModelHost('moss_transcribe', cfg, worker)

    def transcribe(source):
        request = service.submit({'request_id': uuid.uuid4().hex, 'settings': service.settings,
                                  'arguments': {'op': 'transcribe', 'source_path': source}})
        return wait(service, request['request_id'])

    try:
        service.start()
        pid = worker.process.pid
        failed = transcribe(source)
        assert failed['status'] == 'failed' and expected_error in failed['error']
        assert 'result' not in failed
        status = service.status()
        assert status['loaded'] is keep_process
        assert status['phase'] == ('ready' if keep_process else 'unloaded')
        succeeded = transcribe('[0][S01]Hello[1]')
        assert succeeded['status'] == 'completed'
        assert succeeded['result']['segments'][0]['text'] == 'Hello'
        info = succeeded['result']['metadata']['service']
        assert (info['worker_pid'] == pid) is keep_process
        assert info['load_count'] == (1 if keep_process else 2)
    finally:
        service.close()


def test_classified_request_keeps_child_but_runtime_error_retires_it(tmp_path):
    from speech_agent.models.host import ModelHost

    # Run the production JSONL protocol and contract validation in a real child.
    # Only initialization and audio synthesis are replaced with a CPU fixture.
    child = """
from speech_agent.models import worker
from speech_agent.models.stable_audio.contracts import validate_operation
class FixtureRuntime:
    def __init__(self, config):
        pass
    def generate(self, request):
        validate_operation(request['operation'], None, request['target_duration'])
        if request['instruction'] == 'model fault':
            raise ValueError('internal tensor shape error')
        return {}
worker.implementation = lambda name: FixtureRuntime
worker.main()
"""
    worker = JsonlWorker([sys.executable, '-c', child, 'stable_audio'],
                         log_path=tmp_path/'model.log', timeout=5)
    h = ModelHost('stable_audio', {'stable_audio': {}}, worker)
    h.start()
    try:
        def submit(duration, instruction):
            request_id = uuid.uuid4().hex
            h.submit({'request_id': request_id, 'settings': h.settings,
                      'arguments': {'op': 'generate', 'operation': 'text_to_audio',
                                    'target_duration': duration, 'instruction': instruction}})
            return wait(h, request_id)

        pid = h.status()['worker_pid']
        rejection = submit(-1, 'invalid duration')
        assert rejection['status'] == 'failed'
        assert 'InvalidModelRequest: target_duration' in rejection['error']
        assert h.status()['worker_pid'] == pid
        result = submit(5, 'valid')['result']['metadata']['service']
        assert result['worker_pid'] == pid and result['load_count'] == 1
        failure = submit(5, 'model fault')
        assert failure['status'] == 'failed' and 'internal tensor shape' in failure['error']
        assert not h.status()['loaded']
        result = submit(5, 'valid')['result']['metadata']['service']
        assert result['worker_pid'] != pid and result['load_count'] == 2
    finally:
        h.close()
