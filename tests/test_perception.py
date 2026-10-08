import base64
import importlib
import io
import json

import numpy as np
import pytest
import soundfile as sf


def perception():
    return importlib.import_module('speech_agent.perception.qwen')


def audio(tmp_path, name='input.wav', seconds=1, value=0.25):
    path = tmp_path / name
    sf.write(path, np.full((int(8000 * seconds), 1), value, dtype=np.float32), 8000, subtype='FLOAT')
    return path


@pytest.fixture(autouse=True)
def test_key(monkeypatch):
    monkeypatch.setenv('TEST_QWEN_KEY', 'test-key')


def fake_config(**changes):
    common={k:changes.pop(k) for k in ('window_seconds','max_inline_bytes','total_timeout_seconds') if k in changes}
    return {'provider':'cloud',**common,'cloud':{'api_key_env':'TEST_QWEN_KEY',**changes}}


def test_listen_preserves_audio_and_rejects_official_error(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path, value=1.25)
    received = []
    def handle(args):
        samples, sr = sf.read(args['file_path'])
        received.append((samples, sr))
        return [{'type': 'text', 'text': 'A clear voice over faint music.'}]
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle', handle)
    result = p.QwenPerception(fake_config()).listen(source, 'Describe the sounds')
    assert result['answer'] == 'A clear voice over faint music.'
    assert received[0][1] == 8000
    assert np.all(received[0][0] == 1.25)
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle', lambda args: [{'type':'text', 'text':'Error: invalid key'}])
    with pytest.raises(p.PerceptionError, match='invalid key'):
        p.QwenPerception(fake_config()).listen(source, 'Describe the sounds')


def test_missing_credentials_raise_clear_error(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    monkeypatch.delenv('DASHSCOPE_API_KEY', raising=False)
    client = p.QwenPerception({'provider': 'cloud'})
    with pytest.raises(p.PerceptionError, match='DASHSCOPE_API_KEY'):
        client.listen(source, 'Describe the sounds')


def test_transcription_has_no_analysis_or_timestamp_wrapper(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle', lambda args: [{'type':'text','text':'你好呀'}])
    assert p.QwenPerception(fake_config()).transcribe(source) == '你好呀'


def test_official_media_preparation_preserves_float_wav_without_transcoding(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path, value=1.25)
    observed = []
    def network(**kwargs):
        part = kwargs['messages'][0]['content'][0]['input_audio']
        assert part['format'] == 'wav'
        raw = base64.b64decode(part['data'].split(',')[-1])
        data, sr = sf.read(io.BytesIO(raw))
        observed.append((data, sr))
        return 'A clear voice over faint music.', {}
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.call_omni', network)
    assert p.QwenPerception(fake_config()).listen(source, 'Describe the sounds')['answer'] == 'A clear voice over faint music.'
    assert observed[0][1] == 8000
    assert np.all(observed[0][0] == 1.25)


def test_nonfinite_audio_never_reaches_network(tmp_path, monkeypatch):
    p = perception()
    source = tmp_path / 'nan.wav'
    sf.write(source, np.array([0.1, np.nan, np.inf], dtype=np.float32), 8000, subtype='FLOAT')

    def forbidden(**kwargs):
        pytest.fail('Nonfinite input reached the network')
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle', forbidden)
    with pytest.raises(p.PerceptionError, match='finite'):
        p.QwenPerception(fake_config()).listen(source, 'Describe audio')


def test_inline_credential_is_not_an_alternative_configuration():
    with pytest.raises(ValueError,match='api_key'):
        perception().QwenPerception({'api_key':'obsolete'})
