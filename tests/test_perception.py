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


def test_judge_covers_long_audio_losslessly_and_propagates_failure(tmp_path, monkeypatch):
    p = perception()
    original = audio(tmp_path, seconds=3, value=0.25)
    candidate = audio(tmp_path, 'candidate.wav', seconds=4, value=1.25)
    payloads = []
    def call(**kwargs):
        content = kwargs['messages'][-1]['content']
        encoded = content[0]['input_audio']['data'].split(',')[-1]
        raw = base64.b64decode(encoded)
        samples, sr = sf.read(io.BytesIO(raw))
        payloads.append((samples, sr, len(raw), content[-1]['text']))
        return {'status': 'fail' if len(payloads) == 2 else 'pass', 'instruction_satisfied': len(payloads) != 2,
                'unintended_changes': [], 'evidence': ['too loud'] if len(payloads)==2 else [],
                'suggested_correction': 'reduce gain' if len(payloads)==2 else None}
    monkeypatch.setattr('shared.api_omni.call_omni_json', call)
    result = p.QwenPerception(fake_config(max_inline_bytes=100000, window_seconds=1)).review(candidate, 'Edit one word', reference_path=original)
    assert result['status'] == 'fail'
    assert result['coverage_seconds'] == 4
    assert len(payloads) == 4
    assert all(size <= 100000 for _, _, size, _ in payloads)
    assert all(samples.max() == 1.25 for samples, _, _, _ in payloads)
    assert result['suggested_correction'] == 'reduce gain'
    assert 'A' in payloads[0][3] and 'B' in payloads[0][3]


def test_judge_uncertain_and_malformed_never_become_pass(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    monkeypatch.setattr('shared.api_omni.call_omni_json', lambda **kwargs: {'status': 'uncertain', 'instruction_satisfied': None, 'evidence':['cannot tell'], 'unintended_changes': [], 'suggested_correction':None})
    assert p.QwenPerception(fake_config()).review(source, 'change word', reference_path=source)['status'] == 'uncertain'
    monkeypatch.setattr('shared.api_omni.call_omni_json', lambda **kwargs: {'status': 'pass'})
    assert p.QwenPerception(fake_config()).review(source, 'change word', reference_path=source)['status'] == 'judge_error'


def test_missing_credentials_clear_error_and_judge_error(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    monkeypatch.delenv('DASHSCOPE_API_KEY', raising=False)
    client = p.QwenPerception({'provider':'cloud'})
    with pytest.raises(p.PerceptionError, match='DASHSCOPE_API_KEY'):
        client.listen(source, 'Describe the sounds')
    assert client.review(source, 'same', reference_path=source)['status'] == 'judge_error'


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


def test_judge_secret_is_redacted_on_network_error(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    def network(**kwargs):
        raise RuntimeError('failed request key=test-key')
    monkeypatch.setattr('shared.api_omni.call_omni_json', network)
    result = p.QwenPerception(fake_config()).review(source, 'same', reference_path=source)
    assert result['status'] == 'judge_error'
    assert 'test-key' not in json.dumps(result)
    assert '[REDACTED]' in result['evidence'][0]


def test_judge_provides_measured_gain_evidence_for_exact_dsp_requests(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path, value=0.5)
    candidate = audio(tmp_path, 'half.wav', value=0.25)
    prompts = []
    def network(**kwargs):
        prompts.append(kwargs['messages'][0]['content'][-1]['text'])
        return {'status':'pass', 'instruction_satisfied':True, 'unintended_changes':[], 'evidence':[], 'suggested_correction':None}
    monkeypatch.setattr('shared.api_omni.call_omni_json', network)
    result = p.QwenPerception(fake_config()).review(candidate, 'Reduce amplitude by half', reference_path=source)
    assert result['status'] == 'pass'
    measurements = result['windows'][0]['measurements']
    assert measurements['aligned_gain_estimate'] == pytest.approx(0.5)
    assert measurements['gain_fit_residual_rms'] == pytest.approx(0)
    assert measurements['original_rms'] == pytest.approx(0.5)
    assert measurements['candidate_rms'] == pytest.approx(0.25)
    assert 'aligned_gain_estimate' in prompts[0]


def test_different_durations_do_not_claim_uniform_gain(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path, seconds=1, value=0.5)
    candidate = audio(tmp_path, 'long.wav', seconds=2, value=0.25)
    monkeypatch.setattr('shared.api_omni.call_omni_json', lambda **kwargs: {
        'status':'uncertain', 'instruction_satisfied':None, 'unintended_changes':[], 'evidence':[], 'suggested_correction':None})
    result = p.QwenPerception(fake_config(window_seconds=1)).review(candidate, 'Reduce amplitude by half', reference_path=source)
    assert result['measurements']['aligned_gain_estimate'] is None
    assert result['measurements']['original_duration'] == 1
    assert result['measurements']['candidate_duration'] == 2
    assert all(w['measurements']['aligned_gain_estimate'] is None for w in result['windows'])


def test_nonfinite_audio_never_reaches_network(tmp_path, monkeypatch):
    p = perception()
    source = tmp_path / 'nan.wav'
    sf.write(source, np.array([0.1, np.nan, np.inf],dtype=np.float32), 8000, subtype='FLOAT')
    def forbidden(**kwargs):
        pytest.fail('Nonfinite input reached the network')
    monkeypatch.setattr('shared.api_omni.call_omni_json', forbidden)
    result = p.QwenPerception(fake_config()).review(source, 'same', reference_path=source)
    assert result['status'] == 'judge_error'
    assert 'finite' in result['evidence'][0]


def test_inline_credential_is_not_an_alternative_configuration():
    with pytest.raises(ValueError,match='api_key'):
        perception().QwenPerception({'api_key':'obsolete'})
