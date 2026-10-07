import importlib
import os
from pathlib import Path
import sys
import time

import pytest


def api():
    return importlib.import_module('speech_agent.perception.process')


def test_bounded_interface_sends_operation_and_paths_without_credentials(tmp_path, monkeypatch):
    module = api()
    captured = []
    class Worker:
        def __init__(self, command, **kwargs):
            captured.append(kwargs)
        def request(self, payload):
            captured.append(payload)
            return {'status':'ok'} if payload['op']=='listen' else 'hello'
        def cancel(self):
            pass
    monkeypatch.setattr(module, 'JsonlWorker', Worker)
    monkeypatch.setenv('DASHSCOPE_API_KEY','private-test-key')
    client = module.BoundedQwenPerception({'worker_log':str(tmp_path/'worker.log')})
    assert client.listen('audio.wav', 'What is audible?')['status']=='ok'
    assert client.transcribe('audio.wav')=='hello'
    assert captured[0]['timeout']==600
    assert captured[0]['env']['DASHSCOPE_API_KEY']=='private-test-key'
    assert 'private-test-key' not in str(captured[1:])
    client.close()
    with pytest.raises(module.PerceptionError, match='cancelled'):
        client.listen('audio.wav', 'What is audible?')


def test_actual_worker_missing_key_returns_error_and_judge_error(tmp_path, monkeypatch):
    module = api()
    monkeypatch.delenv('SPEECH_ABSENT_TEST_KEY', raising=False)
    client = module.BoundedQwenPerception({'provider':'cloud','cloud':{'api_key_env':'SPEECH_ABSENT_TEST_KEY'},
        'total_timeout_seconds':10,'worker_log':str(tmp_path/'worker.log')})
    try:
        with pytest.raises(module.PerceptionError, match='SPEECH_ABSENT_TEST_KEY'):
            client.listen('audio.wav', 'What is audible?')
        verdict=client.review('b.wav', 'same', reference_path='a.wav')
        assert verdict['status']=='judge_error'
        assert 'SPEECH_ABSENT_TEST_KEY' in str(verdict['evidence'])
    finally:
        client.close()
    assert client._worker.process is None


def test_bounded_judge_deadline_kills_real_process(tmp_path):
    module = api()
    script=tmp_path/'slow.py'
    script.write_text('import sys,time\nfor line in sys.stdin:\n time.sleep(30)\n')
    client=module.BoundedQwenPerception({'total_timeout_seconds':.1})
    client._worker=module.JsonlWorker([sys.executable,str(script)], timeout=.1, log_path=tmp_path/'worker.log')
    start=time.monotonic()
    verdict=client.review('b.wav', 'same', reference_path='a.wav')
    assert time.monotonic()-start<3
    assert verdict['status']=='judge_error'
    assert 'deadline' in str(verdict['evidence']).lower()
    assert client._worker.process is None
    client.close()


def test_transport_error_redacts_custom_environment_key(monkeypatch):
    module=api()
    class Worker:
        def __init__(self,*args,**kwargs):
            pass
        def request(self,payload):
            raise module.EngineError('upstream error with private-unique-secret')
        def cancel(self):
            pass
    monkeypatch.setattr(module,'JsonlWorker',Worker)
    monkeypatch.setenv('CUSTOM_QWEN_KEY','private-unique-secret')
    client=module.BoundedQwenPerception({'provider':'cloud','cloud':{'api_key_env':'CUSTOM_QWEN_KEY'}})
    verdict=client.review('b.wav', 'same', reference_path='a.wav')
    assert verdict['status']=='judge_error'
    assert 'private-unique-secret' not in str(verdict)
    assert '[REDACTED]' in str(verdict)
