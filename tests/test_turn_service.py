from audio_scenarios import rendered_mix, review_candidate
from speech_agent.execution.operations import OperationLog
from speech_agent.execution import TurnContext
from pathlib import Path

import numpy as np
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.tools import ToolExecutor
from test_service import Engines, Perception


def make_service(tmp_path):
    source = tmp_path / 'source.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source, reference_audio=source)
    project.add_clip(project.original_sample_id)
    context = TurnContext.create(project.root, 'Make louder', turn_id='turn_2')
    context.update(output_dir=str(tmp_path / 'turn_2'))
    return ToolExecutor(project, {}, engines=Engines(), perception=Perception(), context=context)


def test_prior_and_current_auk_assets_can_be_edited(tmp_path):
    service = make_service(tmp_path)
    source = service.project.original_sample_id
    OperationLog(service.project.root).record('AuK-generate-tool', 'instruct_tts', {'sample': source})
    result = service.call('AuK-edit-tool', {'sample_id': source, 'instruction': 'Say goodbye'})
    assert OperationLog(service.project.root).for_sample(result['sample_id'])['turn_id'] == 'turn_2'
    next_result = service.call('AuK-edit-tool', {'sample_id': result['sample_id'], 'instruction': 'Again'})
    assert next_result['sample_id'] != result['sample_id']


def test_explicit_listening_uses_original_and_review_uses_target_reference(tmp_path):
    service = make_service(tmp_path)
    original = service.project.sample(service.project.original_sample_id)
    reference = service.project.sample(service.project.state['reference_sample_id'])
    described = review_candidate(service, criteria=None, sample_id=original.sample_id)
    assert all(item['sample_id'] == original.sample_id for item in described)
    render = rendered_mix(service)
    reviews = review_candidate(service, criteria=service.context.instruction, reference_sample_id=reference.sample_id, render_id=render['render_id'])
    assert all(item['reference_sample_id'] == reference.sample_id for item in reviews)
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


def test_followup_to_tts_uses_explicit_prior_asset_as_reference(tmp_path):
    service = make_service(tmp_path)
    sample_id = service.project.original_sample_id
    service.project.state['original_sample_id'] = None
    OperationLog(service.project.root).record('AuK-generate-tool', 'instruct_tts', {'sample': sample_id})
    service.project.update_clip(service.project.clips()[0].clip_id, gain=2)
    render = rendered_mix(service)
    reviews = review_candidate(service, criteria=service.context.instruction, reference_sample_id=sample_id, render_id=render['render_id'])
    assert all(item['criteria'] == ['Make louder'] and item['reference_sample_id'] == sample_id for item in reviews)
