"""Real tool routing with isolated model doubles; inference itself has separate audio tests."""
from pathlib import Path

import pytest
import soundfile as sf

from speech_agent.configuration.loader import load_settings
from speech_agent.models.moss_transcribe.runtime import MODEL_NAME
from speech_agent.execution.router import ToolRouter
from speech_agent.models.clients import EngineManager
from test_service import service


def test_worker_owns_its_input_and_render(service, monkeypatch):
    service.config.update(load_settings(required_engines=()))
    service.config['model_services'] = {'enabled': ['moss_transcribe']}
    source = service.project.original_sample_id
    other = service.project.import_asset(service.project.sample(source).file_path).sample_id
    parent_render = service.project.export()
    service.context.record_render(parent_render)
    router = ToolRouter(service.config)
    router.attach(service, root_id='main', generation=1)
    root = dict(root_id='main', generation=1, agent_id='main')
    call = dict(root_id='main', generation=1, agent_id='worker', call_id='delegated')

    with pytest.raises(ValueError, match='unavailable in the router'):
        router.call('moss_transcribe', {'sample_id': source}, **root)
    router.worker('open', **call, task='identify speakers', input_ids=[source], constraints=[],
                  acceptance_criteria=[], transcript_input_ids=[source])
    worker = router.workers['worker'][1]
    paths = []

    def transcribe(self, source_path, output_dir):
        path = Path(source_path)
        assert path.is_relative_to(worker.executor.project.root)
        assert sf.info(path).frames > 0
        paths.append(path)
        return {'model': MODEL_NAME, 'audio_seconds': sf.info(path).duration, 'raw_text': '[0.00][S01]Test[0.05]',
                'segments': [dict(speaker='S01', start_seconds=0., end_seconds=.05, text='Test')]}

    monkeypatch.setattr(EngineManager, 'moss_transcribe', lambda self, path, output: {
        'model': MODEL_NAME, 'audio_seconds': sf.info(path).duration,
        'raw_text': '[0.00][S01]Test[0.05]', 'segments': []})
    with pytest.raises(ValueError, match='decoded response'):
        router.call('moss_transcribe', {'sample_id': source}, **call)
    assert not worker.executor.context.state['observations']
    monkeypatch.setattr(EngineManager, 'moss_transcribe', transcribe)
    with pytest.raises(KeyError):
        router.call('moss_transcribe', {'sample_id': other}, **call)
    with pytest.raises(ValueError, match='Unknown render_id'):
        router.call('moss_transcribe', {'render_id': parent_render['render_id']}, **call)
    render = router.call('run_python', {
        'code': f'project.add_clip({source!r})\nresult = render_mix()'}, **call)['result']
    worker.audio(source)
    report_args = dict(status='success', artifact_ids=[], conclusion='Corrected transcript based on audio')
    with pytest.raises(ValueError, match=source):
        router.worker('close', **call, **report_args)
    for ref in [{'render_id': render['render_id']}, {'sample_id': source}]:
        result = router.call('moss_transcribe', ref, **call)
        if 'render_id' in ref:
            with pytest.raises(ValueError, match=source):
                router.worker('close', **call, **report_args)
        assert result.items() >= ref.items()
        assert result['segments'][0]['speaker'] == 'S01'
        assert result['raw_text'] == '[0.00][S01]Test[0.05]'
        assert worker.executor.context.state['observations'][-1]['segments'] == result['segments']
    assert paths[0] != paths[1]

    def fail(self, source_path, output_dir):
        raise ValueError('Invalid MOSS segment at character 0: bad timestamp')

    monkeypatch.setattr(EngineManager, 'moss_transcribe', fail)
    with pytest.raises(ValueError, match='bad timestamp'):
        router.call('moss_transcribe', {'sample_id': source}, **call)
    assert len(worker.executor.context.state['observations']) == 2
    delivered = router.worker('close', **call, **report_args)
    assert delivered == report_args | {'transcripts': [{
        'sample_id': source, 'model': MODEL_NAME,
        'segments': [dict(speaker='S01', start_seconds=0., end_seconds=.05, text='Test')],
    }]}
    assert router.worker('close', **call, **report_args) == delivered
    with pytest.raises(ValueError, match='already closed'):
        router.worker('close', **call, **(report_args | {'conclusion': 'changed after publication'}))

    failed = dict(call, agent_id='failed-worker', call_id='failed-call')
    with pytest.raises(ValueError, match='delegated input'):
        router.worker('open', **failed, task='transcribe', input_ids=[source], transcript_input_ids=[other],
                      constraints=[], acceptance_criteria=[])
    router.worker('open', **failed, task='transcribe', input_ids=[source], transcript_input_ids=[source],
                  constraints=[], acceptance_criteria=[])
    with pytest.raises(ValueError, match='bad timestamp'):
        router.call('moss_transcribe', {'sample_id': source}, **failed)
    router.workers['failed-worker'][1].audio(source)
    with pytest.raises(ValueError, match='moss_transcribe failed.*bad timestamp'):
        router.worker('close', **failed, **report_args)
    failure = dict(status='failure', artifact_ids=[], conclusion='MOSS returned a bad timestamp')
    assert router.worker('close', **failed, **failure) == failure
    service.config['model_services']['enabled'] = []
    offline = dict(call, agent_id='offline-worker', call_id='offline-call')
    router.worker('open', **offline, task='transcribe', input_ids=[source], transcript_input_ids=[source],
                  constraints=[], acceptance_criteria=[])
    with pytest.raises(ValueError, match='moss_transcribe is unavailable'):
        router.worker('close', **offline, **report_args)
    router.detach()


def test_auk_source_words_remain_separate_from_diarized_segments(service, monkeypatch):
    service.config['model_services'] = {'enabled': ['moss_transcribe']}
    source = {'sample_id': service.project.original_sample_id}
    transcript = service._source_transcript(**source)
    assert transcript == 'hello'
    monkeypatch.setattr(service.engines, 'moss_transcribe',
                        lambda path, output: {'model': MODEL_NAME, 'audio_seconds': sf.info(path).duration, 'raw_text': '[0][S01]Hi[0.05]',
                                              'segments': [dict(speaker='S01', start_seconds=0.,
                                                                end_seconds=.05, text='Hi')]},
                        raising=False)
    assert service.call('moss_transcribe', source)['segments'][0]['text'] == 'Hi'
    assert service._source_transcript(**source) == transcript
