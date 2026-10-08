from pathlib import Path
import json

import numpy as np
import pytest
import soundfile as sf

from speech_agent.perception.qwen import QwenPerception
from speech_agent.perception.process import BoundedQwenPerception


def audio(tmp_path, name='audio.wav', seconds=125):
    p=tmp_path/name
    sf.write(p, np.ones(int(8000*seconds))*.1,8000,subtype='FLOAT')
    return p


class Transport:

    def __init__(self):
        self.requests = []

    def check_credentials(self):
        pass

    def text(self, path, prompt):
        self.requests.append((sf.info(path).duration, prompt))
        return 'Audible speech.'


def client():
    c=QwenPerception({'provider':'remote'})
    c.transport=Transport()
    return c


def test_listen_answers_question_with_complete_window_coverage(tmp_path):
    c=client()
    result=c.listen(audio(tmp_path),'How many speakers can be heard?')
    assert result['coverage_seconds']==125
    assert [(w['start'],w['end']) for w in result['windows']]==[(0,60),(60,120),(120,125)]
    assert result['answer']
    assert all('How many speakers' in p for _,p in c.transport.requests)
    assert max(n for n,_ in c.transport.requests)<=60


def test_qwen_credentials_are_loaded_only_when_called(tmp_path,monkeypatch):
    # A missing/malformed cloud credential must not prevent a DSP-only agent
    # from constructing its tools; the actual Qwen operation owns the error.
    key=tmp_path/'key';key.write_text('bad key with spaces')
    monkeypatch.delenv('OMNI_TEST_KEY',raising=False)
    p=BoundedQwenPerception({'provider':'cloud','cloud':{'api_key_file':str(key),'api_key_env':'OMNI_TEST_KEY'}})
    assert p._worker.process is None
    with pytest.raises(Exception,match='token'):
        p.listen('unused.wav','What can be heard?')
    assert p._worker.process is None
    p.close()


def test_lazy_credentials_reach_worker_environment_without_entering_request(tmp_path,monkeypatch):
    key=tmp_path/'key';key.write_text('omni-private-test-token')
    monkeypatch.delenv('OMNI_TEST_KEY',raising=False)
    p=BoundedQwenPerception({'provider':'cloud','cloud':{'api_key_file':str(key),'api_key_env':'OMNI_TEST_KEY'}})
    requests=[]
    def request(payload):
        requests.append(payload)
        assert p._worker.env['OMNI_TEST_KEY']=='omni-private-test-token'
        return {'answer':'speech'}
    monkeypatch.setattr(p._worker,'request',request)
    assert p.listen('unused.wav','Describe it')['answer']=='speech'
    assert 'omni-private-test-token' not in json.dumps(requests)
    assert 'api_key_file' not in json.dumps(requests)
    p.close()
