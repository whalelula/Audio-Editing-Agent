import base64
import importlib
import io
import json

import httpx

import numpy as np
import pytest
import soundfile as sf


def perception():
    return importlib.import_module('speech_agent.perception.qwen')


def audio(tmp_path, name='input.wav', seconds=1, value=0.25):
    path = tmp_path / name
    sf.write(path, np.full((int(8000 * seconds), 1), value, dtype=np.float32), 8000, subtype='FLOAT')
    return path


def client(handler, **settings):
    qwen = perception().QwenPerception(settings)
    qwen.transport._transport = httpx.MockTransport(handler)
    return qwen


def reply(text):
    return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': text}}]})


def verdict(**changes):
    return reply(json.dumps({'status': 'pass', 'instruction_satisfied': True, 'evidence': [],
                             'unintended_changes': [], 'suggested_correction': None} | changes))


def audio_request(request):
    content = json.loads(request.content)['messages'][-1]['content']
    audio = next(part for part in content if part['type'] == 'audio_url')
    prompt = next(part['text'] for part in content if part['type'] == 'text')
    raw = base64.b64decode(audio['audio_url']['url'].split(',', 1)[1])
    return raw, prompt


def test_listen_preserves_audio_and_reports_http_error(tmp_path):
    source = audio(tmp_path, value=1.25)
    def listen(request):
        wav, _ = audio_request(request)
        samples, rate = sf.read(io.BytesIO(wav))
        assert rate == 8000
        assert np.all(samples == 1.25)
        return reply('A clear voice over faint music.')

    assert client(listen).listen(source, 'Describe the sounds')['answer'] == 'A clear voice over faint music.'
    failing = client(lambda request: httpx.Response(503, text='service unavailable'))
    with pytest.raises(perception().PerceptionError, match='503'):
        failing.listen(source, 'Describe the sounds')


def test_judge_covers_long_audio_losslessly_and_propagates_failure(tmp_path):
    original = audio(tmp_path, seconds=3, value=0.25)
    candidate = audio(tmp_path, 'candidate.wav', seconds=4, value=1.25)
    payloads = []
    def listen(request):
        raw, prompt = audio_request(request)
        samples, rate = sf.read(io.BytesIO(raw))
        payloads.append((samples, rate, len(raw), prompt))
        if len(payloads) == 2:
            return verdict(status='fail', instruction_satisfied=False,
                           evidence=['too loud'], suggested_correction='reduce gain')
        return verdict()

    result = client(listen, max_inline_bytes=100000, window_seconds=1).review(
        candidate, 'Edit one word', reference_path=original)
    assert result['status'] == 'fail'
    assert result['coverage_seconds'] == 4
    assert len(payloads) == 4
    assert all(size <= 100000 for _, _, size, _ in payloads)
    assert all(samples.max() == 1.25 for samples, _, _, _ in payloads)
    assert result['suggested_correction'] == 'reduce gain'
    assert 'A' in payloads[0][3] and 'B' in payloads[0][3]


def test_judge_uncertain_and_malformed_never_become_pass(tmp_path):
    source = audio(tmp_path)
    uncertain = client(lambda request: verdict(status='uncertain', instruction_satisfied=None, evidence=['cannot tell']))
    malformed = client(lambda request: reply('{"status":"pass"}'))
    assert uncertain.review(source, 'change word', reference_path=source)['status'] == 'uncertain'
    assert malformed.review(source, 'change word', reference_path=source)['status'] == 'judge_error'


def test_transcription_has_no_analysis_or_timestamp_wrapper(tmp_path):
    source = audio(tmp_path)
    assert client(lambda request: reply('你好呀')).transcribe(source) == '你好呀'


def test_judge_provides_measured_gain_evidence_for_exact_dsp_requests(tmp_path):
    source = audio(tmp_path, value=0.5)
    candidate = audio(tmp_path, 'half.wav', value=0.25)
    prompts = []
    def listen(request):
        _, prompt = audio_request(request)
        prompts.append(prompt)
        return verdict()

    result = client(listen).review(candidate, 'Reduce amplitude by half', reference_path=source)
    assert result['status'] == 'pass'
    measurements = result['windows'][0]['measurements']
    assert measurements['aligned_gain_estimate'] == pytest.approx(0.5)
    assert measurements['gain_fit_residual_rms'] == pytest.approx(0)
    assert measurements['original_rms'] == pytest.approx(0.5)
    assert measurements['candidate_rms'] == pytest.approx(0.25)
    assert 'aligned_gain_estimate' in prompts[0]


def test_different_durations_do_not_claim_uniform_gain(tmp_path):
    source = audio(tmp_path, seconds=1, value=0.5)
    candidate = audio(tmp_path, 'long.wav', seconds=2, value=0.25)
    qwen = client(lambda request: verdict(status='uncertain', instruction_satisfied=None), window_seconds=1)
    result = qwen.review(candidate, 'Reduce amplitude by half', reference_path=source)
    assert result['measurements']['aligned_gain_estimate'] is None
    assert result['measurements']['original_duration'] == 1
    assert result['measurements']['candidate_duration'] == 2
    assert all(w['measurements']['aligned_gain_estimate'] is None for w in result['windows'])


def test_nonfinite_audio_never_reaches_network(tmp_path):
    source = tmp_path / 'nan.wav'
    sf.write(source, np.array([0.1, np.nan, np.inf],dtype=np.float32), 8000, subtype='FLOAT')
    def forbidden(request):
        pytest.fail('Nonfinite input reached the network')
    result = client(forbidden).review(source, 'same', reference_path=source)
    assert result['status'] == 'judge_error'
    assert 'finite' in result['evidence'][0]


def test_inline_credential_is_not_an_alternative_configuration():
    with pytest.raises(ValueError,match='api_key'):
        perception().QwenPerception({'api_key':'obsolete'})
