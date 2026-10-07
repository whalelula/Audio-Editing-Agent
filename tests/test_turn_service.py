from speech_agent.execution.operations import OperationLog
from speech_agent.execution import TurnContext
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.tools import ToolExecutor
from test_service import Engines, Perception


def make_service(tmp_path):
    source = tmp_path / 'source.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    baseline = project.import_asset(source)
    context = TurnContext.create(project.root, 'Make louder', turn_id='turn_2')
    context.update(baseline_sample_id=baseline.sample_id,
                                output_dir=str(tmp_path / 'turn_2'))
    return ToolExecutor(project, {}, engines=Engines(), perception=Perception(), context=context)


def test_prior_and_current_auk_assets_can_be_edited(tmp_path):
    service = make_service(tmp_path)
    source = service.project.original_sample_id
    OperationLog(service.project.root).record('AuK-generate-tool', 'instruct_tts', {'sample': source})
    result = service.call('AuK-edit-tool', {'sample_id': source, 'instruction': 'Say goodbye'})
    assert OperationLog(service.project.root).for_sample(result['sample_id'])['turn_id'] == 'turn_2'
    next_result = service.call('AuK-edit-tool', {'sample_id': result['sample_id'], 'instruction': 'Again'})
    assert next_result['sample_id'] != result['sample_id']


def test_explicit_listening_and_final_review_use_turn_baseline(tmp_path):
    service = make_service(tmp_path)
    baseline = service.project.sample(service.context.state['baseline_sample_id'])
    observed = []
    service.perception.listen = lambda path, question: observed.append(path) or {'summary': 'baseline'}
    service.perception.review = lambda candidate, criteria, reference_path=None: observed.append(reference_path) or {'status': 'pass'}
    service.call('omni_listen', {'sample_id': baseline.sample_id, 'question': 'Describe current playback'})
    render = service.call('mixing_render', {})
    service.call('omni_review', {'criteria': service.context.instruction, 'reference_sample_id': service.context.state['baseline_sample_id'], 'render_id': render['render_id']})
    assert observed == [baseline.file_path, baseline.file_path]
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    assert Path(report['output_path']).parent == tmp_path / 'turn_2'
    assert not (service.project.root / 'report.json').exists()


def test_stopped_turn_report_is_separate(tmp_path):
    service = make_service(tmp_path)
    service.call('workflow_stop', {'reason': 'Target is unclear'})
    report = service.finalize_after_agent()
    assert report['status'] == 'uncertain'
    assert (tmp_path / 'turn_2' / 'report.json').exists()
    assert not (service.project.root / 'report.json').exists()


def test_followup_to_tts_is_compared_against_current_playback(tmp_path):
    service = make_service(tmp_path)
    sample_id = service.project.original_sample_id
    service.project.state['original_sample_id'] = None
    OperationLog(service.project.root).record('AuK-generate-tool', 'instruct_tts', {'sample': sample_id})
    called = []
    service.perception.review = lambda candidate, criteria, reference_path=None: called.append(
        (reference_path, criteria)) or {'status': 'pass'}
    service.project.update_clip(service.project.clips()[0].clip_id, gain=2)
    render = service.call('mixing_render', {})
    service.call('omni_review', {'criteria': service.context.instruction, 'reference_sample_id': service.context.state['baseline_sample_id'], 'render_id': render['render_id']})
    assert called == [(service.project.sample(service.context.state['baseline_sample_id']).file_path, 'Make louder')]
