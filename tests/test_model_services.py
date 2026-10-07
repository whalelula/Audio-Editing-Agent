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
