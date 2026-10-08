"""An explicit current export completes a task; optional review is independent."""
from pathlib import Path

import pytest

from test_service import service
from speech_agent.execution.turns import TurnTransaction


def test_finish_completes_without_listening_or_review(service):
    render = service.call('mixing_render', {})
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    assert report['status'] == 'completed'
    assert Path(report['output_path']).is_file()
    assert service.finalize_after_agent() == report


def test_explicit_evidence_supports_completion_report(service):
    render = service.call('mixing_render', {})
    evidence = service.call('omni_listen', {'question': 'Describe audible speech, music and any artifacts', 'render_id': render['render_id']})
    report = service.call('workflow_finish', {'render_id': render['render_id'], 'evidence_ids': [evidence['observation_id']]})
    assert report['status'] == 'completed'
    assert report['evidence'][0]['answer'] == 'one speaker'
    assert 'review' not in report


@pytest.mark.parametrize('rendered', [False, True])
def test_ending_without_explicit_finish_does_not_export_or_commit(service, rendered):
    if rendered:
        service.call('mixing_render', {})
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
    service.call('playing_update', {'clip_id': clip.clip_id, 'properties': {'gain': 2}})
    render = service.call('mixing_render', {})
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    result = transaction.finish(service.finalize_after_agent())
    assert result['status'] == 'completed'
    assert result['committed'] is True
    assert service.project.clips()[0].gain == 2
    assert service.project.state['current_output_path'] == report['output_path']


def test_stale_finished_result_cannot_commit_later_changes(service):
    render = service.call('mixing_render', {})
    service.call('workflow_finish', {'render_id': render['render_id']})
    # A caller may still alter playback after finishing; it must finish again.
    service.call('playing_update', {'clip_id': service.project.clips()[0].clip_id,
                                   'properties': {'gain': 2}})
    report = service.finalize_after_agent()
    assert report['status'] == 'incomplete'
    assert report['output_path'] is None


def test_error_after_finish_retains_candidate_but_is_not_success(service):
    render = service.call('mixing_render', {})
    service.call('workflow_finish', {'render_id': render['render_id']})
    report = service.finalize_after_agent('connection lost')
    assert report['status'] == 'agent_error'
    assert report['error'] == 'connection lost'
