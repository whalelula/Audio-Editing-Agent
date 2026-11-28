"""An explicit current export completes a task; optional review is independent."""
from audio_scenarios import rendered_mix
from pathlib import Path

import pytest

from test_service import service
from speech_agent.execution.turns import TurnTransaction


def test_finish_completes_without_listening_or_review(service):
    render = rendered_mix(service)
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    assert report['status'] == 'completed'
    assert report['review'] is None
    assert Path(report['output_path']).is_file()
    assert service.finalize_after_agent() == report


def test_negative_review_does_not_replace_export_status(service):
    render = rendered_mix(service)
    service.context.record_review({'turn_id': service.context.id, 'render_id': render['render_id'], 'status': 'fail', 'criteria': 'Fulfill the requested change and preserve protected content'})
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    assert report['status'] == 'completed'
    assert report['review']['status'] == 'fail'


@pytest.mark.parametrize('rendered', [False, True])
def test_ending_without_explicit_finish_does_not_export_or_commit(service, rendered):
    if rendered:
        rendered_mix(service)
    before = list(service.context.state['renders'])
    report = service.finalize_after_agent()
    assert report['status'] == 'incomplete'
    assert report['output_path'] is None
    assert service.context.state['renders'] == before
    assert not (service.output_directory/'output.wav').exists()


def test_completed_turn_is_kept_without_review(service):
    transaction = TurnTransaction(service.project, 'Make louder').begin()
    service.context = transaction.context
    clip = service.project.clips()[0]
    service.project.update_clip(clip.clip_id, gain=2)
    render = rendered_mix(service)
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    result = transaction.finish(service.finalize_after_agent())
    assert result['status'] == 'completed'
    assert result['committed'] is True
    assert service.project.clips()[0].gain == 2
    assert service.project.state['current_output_path'] == report['output_path']


def test_stale_finished_result_cannot_commit_later_changes(service):
    render = rendered_mix(service)
    service.call('workflow_finish', {'render_id': render['render_id']})
    # A caller may still alter playback after finishing; it must finish again.
    service.project.update_clip(service.project.clips()[0].clip_id, gain=2)
    report = service.finalize_after_agent()
    assert report['status'] == 'incomplete'
    assert report['output_path'] is None


def test_error_after_finish_retains_candidate_but_is_not_success(service):
    render = rendered_mix(service)
    service.call('workflow_finish', {'render_id': render['render_id']})
    report = service.finalize_after_agent('connection lost')
    assert report['status'] == 'agent_error'
    assert report['error'] == 'connection lost'
