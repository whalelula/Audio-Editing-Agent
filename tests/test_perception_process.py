import importlib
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
    client = module.BoundedQwenPerception({'worker_log':str(tmp_path/'worker.log')})
    assert client.listen('audio.wav', 'What is audible?')['status']=='ok'
    assert client.transcribe('audio.wav')=='hello'
    assert captured[0]['timeout']==600
    assert captured[1]['config'] == {}
    assert captured[1]['arguments']['path'] == 'audio.wav'
    client.close()
    with pytest.raises(module.PerceptionError, match='cancelled'):
        client.listen('audio.wav', 'What is audible?')


def test_actual_worker_reports_missing_audio(tmp_path):
    module = api()
    missing = tmp_path / 'absent.wav'
    client = module.BoundedQwenPerception({'total_timeout_seconds': 10})
    try:
        with pytest.raises(module.PerceptionError, match='absent.wav'):
            client.listen(missing, 'What is audible?')
        verdict = client.review(missing, 'same', reference_path=missing)
        assert verdict['status'] == 'judge_error'
        assert 'absent.wav' in str(verdict['evidence'])
    finally:
        client.close()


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
