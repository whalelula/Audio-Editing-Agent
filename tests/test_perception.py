import base64
import importlib
import io
import json

import numpy as np
import pytest
import soundfile as sf


def perception():
    return importlib.import_module('speech_agent.perception')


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


def profile_payload(start=0., end=1.):
    return {'summary':'A clear voice over faint music.', 'mixture':True,
            'sources':[
                {'id':'s1','kind':'speech','caption':'A clear conversational voice.',
                 'layer':'foreground','intervals':[{'start':start,'end':end}],
                 'language':'English','segments':[{'start':start,'end':end,'text':'hello',
                    'delivery':'neutral','uncertainty':None}]},
                {'id':'s2','kind':'music','caption':'Faint instrumental music.',
                 'layer':'background','intervals':[{'start':start,'end':end}],
                 'language':None,'segments':[]}],
            'overlaps':[{'source_ids':['s1','s2'],'start':start,'end':end}],
            'uncertainties':[], 'task_relevance':'The foreground voice is the requested speech.'}


def test_describe_preserves_audio_and_rejects_official_error(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path, value=1.25)
    received = []
    def handle(args):
        samples, sr = sf.read(args['file_path'])
        received.append((samples, sr))
        return [{'type': 'text', 'text': json.dumps(profile_payload())}]
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle', handle)
    result = p.QwenPerception(fake_config()).describe(source)
    assert result['status'] == 'ok'
    assert result['description'] == 'A clear voice over faint music.'
    assert result['windows'][0]['sources'][0]['segments'][0]['text'] == 'hello'
    assert 'text' not in result['windows'][0]
    assert received[0][1] == 8000
    assert np.all(received[0][0] == 1.25)
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle', lambda args: [{'type':'text', 'text':'Error: invalid key'}])
    with pytest.raises(p.PerceptionError, match='invalid key'):
        p.QwenPerception(fake_config()).describe(source)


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
    result = p.QwenPerception(fake_config(max_inline_bytes=100000, window_seconds=1)).judge(original, candidate, 'Edit one word')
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
    assert p.QwenPerception(fake_config()).judge(source, source, 'change word')['status'] == 'uncertain'
    monkeypatch.setattr('shared.api_omni.call_omni_json', lambda **kwargs: {'status': 'pass'})
    assert p.QwenPerception(fake_config()).judge(source, source, 'change word')['status'] == 'judge_error'


def test_missing_credentials_clear_error_and_judge_error(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    monkeypatch.delenv('DASHSCOPE_API_KEY', raising=False)
    client = p.QwenPerception({'provider':'cloud'})
    with pytest.raises(p.PerceptionError, match='DASHSCOPE_API_KEY'):
        client.describe(source)
    assert client.judge(source, source, 'same')['status'] == 'judge_error'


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
        return json.dumps(profile_payload()), {}
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.call_omni', network)
    assert p.QwenPerception(fake_config()).describe(source)['status'] == 'ok'
    assert observed[0][1] == 8000
    assert np.all(observed[0][0] == 1.25)


def test_profile_prompt_includes_request_without_treating_it_as_observation(tmp_path, monkeypatch):
    p=perception(); source=audio(tmp_path); requests=[]
    def handle(args):
        requests.append(args)
        return [{'type':'text','text':json.dumps(profile_payload())}]
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle',handle)
    result=p.QwenPerception(fake_config()).describe(source,instruction='Extract the quiet speaker')
    prompt=requests[0]['prompt']
    assert 'Extract the quiet speaker' in prompt
    assert 'not evidence' in prompt and 'JSON' in prompt
    assert 'sentence' in prompt and 'unknown' in prompt
    assert 'No separation or editing has been performed' in prompt
    assert requests[0]['max_tokens']==4096
    assert result['windows'][0]['timing']=='estimated'


@pytest.mark.parametrize('problem', ['plain_text','missing_field','bad_time','bad_reference','duplicate_id','invented_word','nan'])
def test_invalid_profile_is_an_error_not_free_text_fallback(tmp_path, monkeypatch, problem):
    p=perception(); source=audio(tmp_path); payload=profile_payload()
    if problem=='missing_field':del payload['sources']
    if problem=='bad_time':payload['sources'][0]['segments'][0]['end']=2.
    if problem=='bad_reference':payload['overlaps'][0]['source_ids']=['s1','missing']
    if problem=='duplicate_id':payload['sources'][1]['id']='s1'
    if problem=='invented_word':payload['sources'][0]['segments'][0]['text']=None
    if problem=='nan':payload['sources'][0]['segments'][0]['end']=float('nan')
    text='One speaker.' if problem=='plain_text' else json.dumps(payload)
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle',lambda args:[{'type':'text','text':text}])
    with pytest.raises(p.PerceptionError,match='profile'):
        p.QwenPerception(fake_config()).describe(source)


def test_unknown_words_and_times_remain_explicit(tmp_path, monkeypatch):
    p=perception(); source=audio(tmp_path); payload=profile_payload()
    segment=payload['sources'][0]['segments'][0]
    segment.update(start=None,end=None,text=None,uncertainty='Words and exact timing are unclear.')
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle',lambda args:[{'type':'text','text':json.dumps(payload)}])
    result=p.QwenPerception(fake_config()).describe(source)
    assert result['windows'][0]['sources'][0]['segments'][0]==segment


def test_profile_covers_all_windows_without_merging_speaker_identity(tmp_path, monkeypatch):
    p=perception(); source=audio(tmp_path,seconds=3); calls=[]
    def handle(args):
        start=len(calls); calls.append(args)
        text=json.dumps(profile_payload(start,start+1))
        # Later windows may carry presentation fences; parsing must not trigger new calls.
        return [{'type':'text','text':f'```json\n{text}\n```' if start else text}]
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle',handle)
    result=p.QwenPerception(fake_config(window_seconds=1)).describe(source,instruction='Extract speech')
    assert [(w['start'],w['end']) for w in result['windows']]==[(0,1),(1,2),(2,3)]
    assert len(calls)==3
    assert [w['sources'][0]['id'] for w in result['windows']]==['s1']*3
    assert '[2.000–3.000s]' in result['description']


def test_profile_accepts_rounded_prompt_boundaries_without_extending_audio(tmp_path, monkeypatch):
    import re
    p=perception(); source=tmp_path/'stereo44100.wav'
    sf.write(source,np.full((44100*40,2),.1,dtype='float32'),44100,subtype='FLOAT')
    def handle(args):
        start,end=map(float,re.search(r'\[([\d.]+), ([\d.]+)\)',args['prompt']).groups())
        return [{'type':'text','text':json.dumps(profile_payload(start,end))}]
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle',handle)
    result=p.QwenPerception(fake_config()).describe(source)
    assert len(result['windows'])==3
    assert result['windows'][-1]['end']==40
    for w in result['windows']:
        for s in w['sources']:
            for interval in s['intervals']+s['segments']:
                assert w['start'] <= interval['start'] < interval['end'] <= w['end']


def test_pure_speech_and_silence_do_not_require_invented_sources(tmp_path, monkeypatch):
    p=perception(); source=audio(tmp_path); payload=profile_payload()
    payload.update(mixture=False,sources=payload['sources'][:1],overlaps=[])
    monkeypatch.setattr('qwen_mm_plugins_api.omni.perceive_media.handle',lambda args:[{'type':'text','text':json.dumps(payload)}])
    assert len(p.QwenPerception(fake_config()).describe(source)['windows'][0]['sources'])==1
    payload.update(summary='Silence.',sources=[],task_relevance='No speech is audible.')
    assert p.QwenPerception(fake_config()).describe(source)['windows'][0]['sources']==[]


def test_judge_secret_is_redacted_on_network_error(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    def network(**kwargs):
        raise RuntimeError('failed request key=test-key')
    monkeypatch.setattr('shared.api_omni.call_omni_json', network)
    result = p.QwenPerception(fake_config()).judge(source, source, 'same')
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
    result = p.QwenPerception(fake_config()).judge(source, candidate, 'Reduce amplitude by half')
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
    result = p.QwenPerception(fake_config(window_seconds=1)).judge(source, candidate, 'Reduce amplitude by half')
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
    result = p.QwenPerception(fake_config()).judge(source,source,'same')
    assert result['status'] == 'judge_error'
    assert 'finite' in result['evidence'][0]


def test_content_judge_does_not_treat_phase_residual_as_audible_damage(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    prompts=[]
    def network(**kwargs):
        prompts.append(kwargs['messages'][0]['content'][-1]['text'])
        return {'status':'pass','instruction_satisfied':True,'unintended_changes':[], 'evidence':[], 'suggested_correction':None}
    monkeypatch.setattr('shared.api_omni.call_omni_json', network)
    result=p.QwenPerception(fake_config()).judge(source,source,'Replace day with night',stage='editing')
    assert result['status']=='pass'
    assert 'never standalone evidence of audible damage' in prompts[0]
    assert 'Do not require sample-exact waveforms or phase alignment' in prompts[0]
    assert 'missing words' in prompts[0]


def test_model_edit_correction_respects_whole_sample_v1_capabilities(tmp_path, monkeypatch):
    p = perception()
    source = audio(tmp_path)
    prompts=[]
    def network(**kwargs):
        prompts.append(kwargs['messages'][0]['content'][-1]['text'])
        return {'status':'pass','instruction_satisfied':True,'unintended_changes':[], 'evidence':[], 'suggested_correction':None}
    monkeypatch.setattr('shared.api_omni.call_omni_json', network)
    p.QwenPerception(fake_config()).judge(source,source,'Replace day with night; keep other words unchanged',stage='editing')
    assert 'V1 edits an entire AudioSample' in prompts[0]
    assert 'Do not suggest cropping, splicing, local waveform replacement or bit-exact' in prompts[0]
    assert 'Semantic preservation of other words is still required' in prompts[0]


def test_inline_credential_is_not_an_alternative_configuration():
    with pytest.raises(ValueError,match='api_key'):
        perception().QwenPerception({'api_key':'obsolete'})


@pytest.mark.parametrize('reference', [False,True])
def test_generation_judge_listens_to_complete_utterance_and_voice_only(tmp_path,monkeypatch,reference):
    candidate=audio(tmp_path,'generated.wav',seconds=2,value=.5)
    ref=audio(tmp_path,'reference.wav',seconds=1,value=.25) if reference else None
    requests=[]
    def call(**kwargs):
        content=kwargs['messages'][0]['content']; requests.append(content)
        data,sr=sf.read(io.BytesIO(base64.b64decode(content[0]['input_audio']['data'].split(',')[-1])))
        assert len(data)/sr==(4 if reference else 2)
        assert np.all(data[-16000:]==.5)
        return dict(status='pass',instruction_satisfied=True,unintended_changes=[],evidence=['complete'],suggested_correction=None)
    monkeypatch.setattr('shared.api_omni.call_omni_json',call)
    result=perception().QwenPerception(fake_config()).judge_generation(candidate,'Say Hello world',
        target_text='Hello world',style='calm',reference_path=ref)
    assert result['status']=='pass' and result['coverage_seconds']==2
    assert 'Hello world' in requests[0][-1]['text']
    if reference: assert 'voice identity only' in requests[0][-1]['text']


@pytest.mark.parametrize('settings',[{'window_seconds':1},{'max_inline_bytes':4096}])
def test_generation_review_does_not_guess_text_alignment_when_over_budget(tmp_path,monkeypatch,settings):
    candidate=audio(tmp_path,seconds=2)
    def fail(**kwargs):raise AssertionError('Over-budget utterance must not be partially reviewed')
    monkeypatch.setattr('shared.api_omni.call_omni_json',fail)
    result=perception().QwenPerception(fake_config(**settings)).judge_generation(candidate,'Say hello',target_text='hello')
    assert result['status']=='uncertain' and result['coverage_seconds']==0


def test_generation_judge_malformed_response_is_error(tmp_path,monkeypatch):
    monkeypatch.setattr('shared.api_omni.call_omni_json',lambda **kwargs:{'status':'pass'})
    result=perception().QwenPerception(fake_config()).judge_generation(audio(tmp_path),'Say hello',target_text='hello')
    assert result['status']=='judge_error'
