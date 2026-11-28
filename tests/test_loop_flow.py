"""Worker binding, private candidates and publish-only communication over HTTP."""
from io import BytesIO
import json
from pathlib import Path

import pytest
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from speech_agent.audio import Project
from speech_agent.configuration.loader import load_settings
from speech_agent.models.moss_transcribe.runtime import MODEL_NAME
from speech_agent.execution.context import TurnContext
from speech_agent.execution.router import ToolRouter
from speech_agent.execution.tools import ToolExecutor
from speech_agent.interfaces.http import create_app
from test_service import Engines


def half_gain(sample_id):
    return {'code': f"""
sample = project.sample({sample_id!r})
sf.write('half.wav', sample.data * .5, sample.sample_rate, subtype='FLOAT')
result = project.import_asset('half.wav').sample_id
"""}


def test_worker_call_isolation_review_publish_and_python(tmp_path, monkeypatch):
    original = tmp_path / 'voice.wav'
    sf.write(original, np.full(200, .125), 8000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', original)
    source = project.original_sample_id
    config = load_settings(required_engines=())
    config['model_services'] = {'enabled': ['sam']}
    parent = ToolExecutor(project, config, context=TurnContext.create(project.root, 'remove door'))
    router = ToolRouter(config)
    route = router.for_session('root')
    route.attach(parent, root_id='root', generation=7)
    root = dict(root_id='root', generation=7, agent_id='root')
    a = root | dict(agent_id='A', call_id='one')
    b = root | dict(agent_id='B', call_id='two')
    params = dict(task='remove door', input_ids=[source],
                  constraints=[], acceptance_criteria=['keep speech'])
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda cfg: Engines())

    moss_available = True

    def review(expert, **arguments):
        assert expert == 'moss'
        if not moss_available:
            raise ValueError('MOSS-Audio unavailable')
        assert Path(arguments['candidate_path']).is_file()
        if not arguments['criteria']:
            assert arguments['reference_path'] is None
            return dict(expert='moss', description='speech')
        if arguments['reference_path'] is not None:
            assert Path(arguments['reference_path']).read_bytes() == original.read_bytes()
        return dict(expert='moss', judgment='accept', evidence='voice intact')

    monkeypatch.setattr('speech_agent.perception.expert_review.review_audio', review)

    def qwen_review(*, moss_review, criteria, audio_paths, timeline, **context):
        assert moss_review['expert'] == 'moss'
        assert list(audio_paths) == [entry['role'] for entry in timeline]
        assert all(Path(path).is_file() for path in audio_paths.values())
        return dict(model='fixture-qwen', evaluation='The voice is intact.',
                    acceptance='accept' if criteria else 'not_requested')

    monkeypatch.setattr('speech_agent.perception.expert_review.qwen_review', qwen_review)
    with TestClient(create_app(router, 'test'), headers={'Authorization': 'Bearer test'}) as client:
        def post(endpoint, body):
            response = client.post(endpoint, json=body)
            assert response.is_success, response.text
            return response.json()

        assert client.post('/worker/open', json=a | params | dict(tool_names=['run_python'])).status_code == 422
        assert post('/worker/open', a | params) == {
            'input_ids': [source], 'attachment_sample_ids': {'audio1': source},
        }
        assert client.post('/worker/open', json=(a | params | dict(agent_id='X'))).status_code == 400
        args = dict(arguments=dict(sample_id=source, description='close door'))
        # New workers constructed by ToolExecutor each get their own model client.
        assert client.post('/tools/sam-separation-tool', json=root | args).status_code == 400
        candidate = post('/tools/sam-separation-tool', a | args)
        residual = candidate['residual_id']
        target = candidate['target_id']
        stems = {sid: client.post('/worker/audio', json=a | dict(sample_id=sid)).content
                 for sid in (target, residual)}
        for nested in ('omni_listen', 'omni_transcribe', 'omni_review'):
            assert 'unavailable in the worker' in client.post('/tools/'+nested, json=a | dict(arguments={})).text
        selections = [{'sample_id': sid} for sid in (candidate['target_id'], residual, source)]
        media = client.post('/worker/audio', json=a | dict(selections=selections))
        assert media.status_code == 200, media.text
        timeline = json.loads(media.headers['x-audio-regions'])
        samples, rate = sf.read(BytesIO(media.content))
        for sel, region, gain in zip(selections, timeline, [.6, .4, 1.]):
            assert region['sample_id'] == sel['sample_id']
            left, right = [round(region[k]*rate) for k in ('audio_start', 'audio_end')]
            np.testing.assert_allclose(samples[left:right], .125*gain, atol=1e-6)
        def python(binding, code):
            return post('/tools/run_python', binding | dict(arguments={'code': code}))

        assets = "result = list(project.snapshot()['assets'])"
        assert set(python(a, assets)['result']) == {source, residual, candidate['target_id']}
        assert client.post('/tools/run_python', json=root | dict(agent_id='A', arguments={'code': assets})).status_code == 400
        assert set(python(root, assets)['result']) == {source}
        processed = post('/tools/run_python', a | dict(arguments=half_gain(residual)))
        processed_id, = processed['new_sample_ids']
        assert processed['result'] == processed_id
        assert processed['worker_audio'] == [dict(sample_id=processed_id, label='sample')]
        measure = python(a, f"result = float(np.max(abs(project.sample({processed_id!r}).data)))")
        assert measure['result'] == pytest.approx(.025)
        assert not measure['worker_audio']
        python(a, f'project.add_clip({source!r}, source_end=.01)')
        first_render = python(a, 'render_mix()')
        python(a, f'project.add_clip({residual!r}, position=.01, source_offset=.01, gain=.5)')
        render = python(a, 'render_mix()')
        repeated = python(a, 'render_mix()')
        assert repeated['render_id'] == render['render_id'] and repeated['sample_id'] == render['sample_id']
        assert not repeated['new_sample_ids']
        assert first_render['sample_id'] != render['sample_id']
        assert project.state['playlist']['clips'] == {}
        assert set(project.state['assets']) == {source}
        finished = render['sample_id']
        description = post('/worker/review', a | dict(sample_id=finished, question='What is audible?'))
        assert all('description' in item for item in description['reviews'])
        close = dict(status='success', artifact_ids=[finished], conclusion='done')
        assert client.post('/worker/close', json=a | close).status_code == 400
        reviews = post('/worker/review', a | dict(sample_id=finished, reference_sample_id=source,
                       question='door and speech?', criteria=['keep speech']))
        assert [item['expert'] for item in reviews['reviews']] == ['moss']
        denied = client.post('/tools/workflow_finish', json=a | dict(arguments=dict(render_id=render['render_id'])))
        assert denied.status_code == 400 and 'unavailable in the worker' in denied.text
        assert not (parent.context.output_directory / 'output.wav').exists()
        assert not parent.context.state.get('completion_report')
        assert parent.context.state['reviews'] == [] and parent.context.state['observations'] == []
        assert client.post('/worker/close', json=a | close | dict(artifact_ids=[])).status_code == 400
        delivered = post('/worker/close', a | close)
        assert {k: delivered[k] for k in close} == close
        assert delivered['sam_pairs'] == [dict(source_id=source, description='close door',
                                              target_id=target, residual_id=residual)]
        assert [item['sample_id'] for item in delivered['listener_reviews']] == [finished]
        assert delivered['listener_reviews'][0]['acceptance'] == 'accept'
        assert post('/worker/close', a | close) == delivered
        assert set(python(root, assets)['result']) == {source, finished, target, residual}
        assert client.post('/worker/audio', json=a | dict(sample_id=source)).status_code == 400
        opened = post('/worker/open', b | params | dict(input_ids=[finished, target, residual]))
        assert opened['attachment_sample_ids'] == {}  # Generated assets have no user attachment number.
        wav = client.post('/worker/audio', json=b | dict(sample_id=finished))
        assert wav.headers['content-type'] == 'audio/wav' and wav.content.startswith(b'RIFF')
        for sid, expected in stems.items():
            replay = client.post('/worker/audio', json=b | dict(sample_id=sid))
            assert replay.is_success and replay.content == expected
        assert len(route.workers['A'][1].executor.engines.calls) == 1
        assert route.workers['B'][1].executor.engines.calls == []
        for unavailable in [source, processed_id, first_render['sample_id']]:
            assert client.post('/worker/audio', json=b | dict(sample_id=unavailable)).status_code == 400
            denied_media = client.post('/worker/audio', json=b | dict(selections=[{'sample_id': unavailable}]))
            assert denied_media.status_code == 400
        assert client.post('/worker/audio', json=b | dict(call_id='one', sample_id=residual)).status_code == 400
        assert client.post('/worker/audio', json=b | dict(generation=8, sample_id=residual)).status_code == 400
        reason = 'correction budget exhausted'
        denied = client.post('/tools/workflow_stop', json=b | dict(arguments=dict(reason=reason)))
        assert denied.status_code == 400 and 'unavailable in the worker' in denied.text
        assert not parent.context.state.get('stopped')
        failure = dict(status='failure', artifact_ids=[], conclusion=reason)
        assert post('/worker/close', b | failure) == failure
        description_id = root | dict(agent_id='D', call_id='describe')
        post('/worker/open', description_id | dict(task='Describe the recording', input_ids=[source], constraints=[], require_listener=True))
        described = dict(status='success', artifact_ids=[], conclusion='MOSS reports speech.')
        assert client.post('/worker/close', json=description_id | described).status_code == 400
        pair = post('/worker/review', description_id | dict(sample_id=source, question='What is audible?'))
        assert {r['expert'] for r in pair['reviews']} == {'moss'}
        answer = post('/worker/close', description_id | described)
        assert answer['status'] == 'success' and answer['listener_reviews'][0]['sample_id'] == source
        assert set(project.state['assets']) == {source, finished, target, residual}
        assessment = root | dict(agent_id='E', call_id='evaluate-input')
        post('/worker/open', assessment | dict(task='Evaluate speech clarity', input_ids=[source],
                                               constraints=[], require_listener=True))
        assess = dict(sample_id=source, reference_sample_id=source, question='Is speech clear?', criteria=['clarity'])
        unrelated = post('/tools/sam-separation-tool', assessment | args)['residual_id']
        post('/worker/review', assessment | assess | dict(sample_id=unrelated))
        assert client.post('/worker/close', json=assessment | described).status_code == 400
        moss_available = False
        failed = post('/worker/review', assessment | assess)
        assert failed['review_status'] == 'incomplete' and 'MOSS-Audio unavailable' in failed['moss_error']
        assert client.post('/worker/close', json=assessment | described).status_code == 400
        moss_available = True
        graded = post('/worker/review', assessment | assess)
        assert [answer['judgment'] for answer in graded['reviews']] == ['accept']
        text_result = dict(status='success', artifact_ids=[], conclusion='The speech meets the clarity criterion.')
        assert post('/worker/close', assessment | text_result)['listener_reviews'][0]['acceptance'] == 'accept'
        mixed = root | dict(agent_id='M', call_id='mix')
        post('/worker/open', mixed | dict(task='Make a candidate and describe it', input_ids=[source],
                                         constraints=[], require_listener=True))
        separation = post('/tools/sam-separation-tool', mixed | args)
        target, other = separation['target_id'], separation['residual_id']
        post('/worker/review', mixed | dict(sample_id=target, question='Describe this new sample'))
        assert client.post('/worker/close', json=mixed | close | dict(artifact_ids=[other])).status_code == 400
        selected = post('/worker/close', mixed | close | dict(artifact_ids=[target]))
        assert selected['artifact_ids'] == [target]
        assert [item['sample_id'] for item in selected['listener_reviews']] == [target]
        assert selected['sam_pairs'] == [dict(source_id=source, description='close door',
                                              target_id=target, residual_id=other)]
        assert not project.state['playlist']['clips']
        # Implicit recovery retries return the same published bytes; another close cannot reuse the call.
        recovery = root | dict(agent_id='R', call_id='recovery')
        post('/worker/open', recovery | params)
        recovered = post('/tools/sam-separation-tool', recovery | args)['target_id']
        wav = client.post('/worker/audio', json=recovery | dict(sample_id=recovered)).content
        moss_available = False
        incomplete = post('/worker/review', recovery | assess | dict(sample_id=recovered, criteria=['keep speech']))
        assert incomplete['review_status'] == 'incomplete' and incomplete['reviews'] == []
        salvage = dict(status='incomplete', artifact_ids=[], conclusion='Cannot verify this candidate')
        delivery = post('/worker/close', recovery | salvage)
        assert delivery['status'] == 'incomplete' and delivery['artifact_ids'] == [recovered]
        assert delivery['listener_reviews'][0]['moss_error'] == incomplete['moss_error']
        assert post('/worker/close', recovery | salvage) == delivery
        assert client.post('/worker/close', json=recovery | salvage | dict(artifact_ids=[recovered])).status_code == 400
        assert Path(project.sample(recovered).file_path).read_bytes() == wav
        generation = root | dict(agent_id='G', call_id='generation')
        post('/worker/open', generation | dict(task='Generate from text', input_ids=[], constraints=[]))
        assert client.post('/worker/close', json=generation | described).status_code == 400
        processed = post('/tools/run_python', root | dict(arguments=half_gain(finished)))
        np.testing.assert_allclose(project.sample(processed['result']).data, project.sample(finished).data * .5)
    router.detach()
    assert parent.close() == []


@pytest.mark.parametrize('requested_status', ['incomplete', 'failure'])
def test_worker_sam_pairs_without_a_selected_candidate(tmp_path, monkeypatch, requested_status):
    from speech_agent.execution.worker import WorkerCall

    wav = tmp_path/'source.wav'
    sf.write(wav, np.ones(200)*.125, 8000, subtype='FLOAT')
    root = Project.create(tmp_path/'project', wav)
    source = root.original_sample_id
    cfg = load_settings(required_engines=())
    cfg['model_services'] = {'enabled': ['sam']}
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda _: Engines())
    parent = ToolExecutor(root, cfg, context=TurnContext.create(root.root, 'separate'))
    call = WorkerCall(parent, root_id='r', generation=1, agent_id='w', call_id='c', task='separate',
                      input_ids=[source], constraints=[], acceptance_criteria=['identify music'])
    pairs = []
    for description in ['speech', 'music']:
        result = call.tool('sam-separation-tool', dict(sample_id=source, description=description))
        pairs.append(dict(source_id=source, description=description,
                          target_id=result['target_id'], residual_id=result['residual_id']))
    closed = call.close(status=requested_status, artifact_ids=[], conclusion='No candidate selected')
    assert closed['status'] == 'failure' and closed['artifact_ids'] == []
    if requested_status == 'incomplete':
        assert closed['sam_pairs'] == pairs
        for pair in pairs:
            for key in ('target_id', 'residual_id'):
                assert Path(root.sample(pair[key]).file_path).read_bytes() == call.audio(pair[key])
    else:
        # Explicit failure is the cancellation path; it publishes no assets.
        assert 'sam_pairs' not in closed and set(root.state['assets']) == {source}
    assert not closed.get('listener_reviews') and not root.state['playlist']['clips']
    assert parent.close() == []

@pytest.mark.parametrize('name,arguments,status', [
    ('workflow_finish', {'summary': 'Complete'}, 'completed'),
    ('workflow_stop', {'reason': 'Cannot complete'}, 'uncertain'),
])
def test_only_root_may_finalize_its_project(tmp_path, name, arguments, status):
    project = Project.create(tmp_path/'project')
    config = load_settings(required_engines=())
    # Check backend admission even if a caller constructs settings without config validation.
    config['loop']['worker_tools'].append(name)
    parent = ToolExecutor(project, config, context=TurnContext.create(project.root, 'inspect'))
    router = ToolRouter(config)
    router.attach(parent, root_id='root', generation=1)
    root = dict(root_id='root', generation=1, agent_id='root')
    child = root | dict(agent_id='child', call_id='delegate')
    try:
        router.worker('open', **child, task='Inspect private project', input_ids=[], constraints=[], acceptance_criteria=[])
        with pytest.raises(ValueError, match='unavailable in the worker'):
            router.call(name, arguments, **child)
        with pytest.raises(ValueError, match='require an active call binding'):
            router.call(name, arguments, **(root | dict(agent_id='child')))
        router.call('run_python', {'code': 'result = project.snapshot()'}, **child)
        result = router.worker('close', **child, status='success', artifact_ids=[], conclusion='Private project inspected')
        assert result['status'] == 'success' and result['artifact_ids'] == []
        assert not (parent.context.output_directory/'report.json').exists()
        assert router.call(name, arguments, **root)['status'] == status
    finally:
        router.detach()
        parent.close()


def test_worker_auk_uses_moss_for_its_own_source(tmp_path, monkeypatch):
    from speech_agent.execution.worker import WorkerCall
    from test_tts import Engines as AuK

    wav = tmp_path/'in.wav'
    sf.write(wav, np.ones(800)*.1, 8000)
    project = Project.create(tmp_path/'private', wav)
    source = project.original_sample_id
    config = load_settings(required_engines=())
    config['model_services'] = {'enabled': ['auk', 'moss_transcribe']}
    parent = ToolExecutor(project, config,
                          context=TurnContext.create(project.root, 'test native transcription'))
    au_k = AuK()
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda _: au_k)
    call = WorkerCall(parent, root_id='root', generation=1, agent_id='worker', call_id='call',
                      task='edit', input_ids=[source], constraints=[], acceptance_criteria=[])
    def recursive_transcription(sample_id):
        pytest.fail('delegated AuK called Qwen perception')
    monkeypatch.setattr(call.executor, '_source_transcript', recursive_transcription)
    monkeypatch.setattr(au_k, 'moss_transcribe', lambda path, output: {
        'model': MODEL_NAME, 'audio_seconds': sf.info(path).duration, 'raw_text': '[0][S01]model text[0.1]',
        'segments': [dict(speaker='S01', start_seconds=0., end_seconds=.1, text='model text')]}, raising=False)
    unrelated = call.tool('run_python', half_gain(source))['result']
    call.tool('moss_transcribe', {'sample_id': unrelated})
    for name, field in [('AuK-edit-tool', 'sample_id'), ('AuK-generate-tool', 'reference_sample_id')]:
        for extra in [{}, {'transcript': 'invented'}, {'transcript': ''}]:
            with pytest.raises(ValueError, match=source):
                call.tool(name, {field: source, 'instruction': 'Speak calmly'} | extra)
    call.tool('moss_transcribe', {'sample_id': source})
    call.tool('AuK-edit-tool', {'sample_id': source, 'instruction': 'Speak calmly'})
    assert au_k.requests[-1]['transcript'] == 'model text'
    for name, field, transcript in [('AuK-edit-tool', 'sample_id', 'I heard speech'),
                                    ('AuK-generate-tool', 'reference_sample_id', '')]:
        args = {field: source, 'instruction': 'Make a new recording'}
        result = call.tool(name, args | {'transcript': transcript})
        assert result['worker_audio'][0]['sample_id'] == result['sample_id']
        assert au_k.requests[-1]['transcript'] == (transcript or '[NO_SPEECH]')
    result = call.tool('AuK-generate-tool', {'instruction': 'Generate speech'})
    assert result['worker_audio'][0]['sample_id'] == result['sample_id']
    assert au_k.requests[-1]['transcript'] is None

def test_native_audio_range_budget_and_continuation(tmp_path):
    from speech_agent.execution.worker import WorkerCall

    rate = 8000
    path = tmp_path/'source.wav'
    data = np.linspace(-.5, .5, rate * 2, dtype=np.float32)
    sf.write(path, data, rate, subtype='FLOAT')
    project = Project.create(tmp_path/'project', path)
    cfg = load_settings(required_engines=())
    cfg['qwen'].update(window_seconds=.25, max_inline_bytes=4096)
    parent = ToolExecutor(project, cfg, context=TurnContext.create(project.root, 'describe both excerpts'))
    source = project.original_sample_id
    call = WorkerCall(parent, root_id='r', generation=1, agent_id='w', call_id='c', task='listen',
                      input_ids=[source], constraints=[], acceptance_criteria=[])
    selections = [{'sample_id': source, 'start_seconds': 0.0, 'end_seconds': None},
                  {'sample_id': source, 'start_seconds': 1.0, 'end_seconds': 1.2}]
    raw, regions = call.media(selections)
    assert len(raw) <= cfg['qwen']['max_inline_bytes']
    samples, sr = sf.read(BytesIO(raw))
    assert sr == rate and len(samples)/sr <= cfg['qwen']['window_seconds']
    for selected, span in zip(selections, regions):
        assert span['source_duration'] == 2.0 and span['source_start'] == selected['start_seconds']
        assert span['source_end'] < (selected['end_seconds'] or 2)
        start, end = [round(span[k]*sr) for k in ('audio_start', 'audio_end')]
        np.testing.assert_array_equal(samples[start:end],
            data[round(sr*span['source_start']):round(sr*span['source_end'])])
    start = regions[0]['source_end']
    chunk, following = call.media([{'sample_id': source, 'start_seconds': start, 'end_seconds': None}])
    assert following[0]['source_start'] == start
    assert sf.read(BytesIO(chunk))[0][0] == data[round(sr*start)]
