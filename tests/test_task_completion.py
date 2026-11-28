"""Completion records a decision independently of audio export and review."""
from audio_scenarios import rendered_mix, review_candidate
import pytest

from test_service import service
from speech_agent.execution.turns import TurnTransaction


@pytest.mark.parametrize('changed', [False, True])
def test_finish_without_export_commits_and_tracks_current_output(service, changed):
    service.project.state['current_output_path'] = 'previous.wav'
    transaction = TurnTransaction(service.project, 'Inspect or edit').begin()
    service.context = transaction.context
    if changed:
        service.project.update_clip(service.project.clips()[0].clip_id, gain=2)
    report = service.call('workflow_finish', {'summary': 'Requested work is complete'})
    assert report['status'] == 'completed'
    assert report['output_path'] is None
    assert not service.context.state['renders']
    assert service.finalize_after_agent() == report
    assert transaction.finish(report)['committed']
    assert service.project.state['current_output_path'] == (None if changed else 'previous.wav')


def test_no_export_completion_is_invalidated_by_later_playback_changes(service):
    service.call('workflow_finish', {'summary': 'Analysis complete'})
    service.project.update_clip(service.project.clips()[0].clip_id, gain=2)
    assert service.finalize_after_agent()['status'] == 'incomplete'


def test_review_uses_explicit_criteria_and_reference_without_completion(service):
    render = rendered_mix(service)
    criteria = 'Say goodbye; preserve speaker'
    reviews = review_candidate(service, render_id=render['render_id'], criteria=criteria,
                               reference_sample_id=service.project.original_sample_id, judgment='revise')
    assert all(item['reference_sample_id'] == service.project.original_sample_id and
               item['criteria'] == [criteria] and item['judgment'] == 'revise' for item in reviews)
    assert service.finalize_after_agent()['status'] == 'incomplete'


def test_task_completion_does_not_need_python_plugin(service):
    service.config['plugins'] = {'python': {'enabled': False}}
    report = service.call('workflow_finish', {'summary': 'No edit needed'})
    assert report['status'] == 'completed'


def test_analysis_after_duration_change_keeps_current_export(service):
    first = TurnTransaction(service.project, 'Delay the audio').begin()
    service.context = first.context
    service.project.update_clip(service.project.clips()[0].clip_id, position=.2)
    render = rendered_mix(service)
    report = service.call('workflow_finish', {'render_id': render['render_id']})
    first.finish(report)
    second = TurnTransaction(service.project, 'Analysis only').begin()
    service.context = second.context
    second.finish(service.call('workflow_finish', {'summary': 'Analysis complete'}))
    assert service.project.state['current_output_path'] == report['output_path']
    assert service.project.clips()[0].position == .2
    assert service.project.state['playlist']['empty_duration'] == 0


def test_repeated_no_export_finish_refreshes_completion_after_playback_change(service):
    transaction = TurnTransaction(service.project, 'Update playback').begin()
    service.context = transaction.context
    service.call('workflow_finish', {'summary': 'Done'})
    service.project.update_clip(service.project.clips()[0].clip_id, gain=2)
    service.call('workflow_finish', {'summary': 'Done'})
    report = service.finalize_after_agent()
    assert report['status'] == 'completed'
    assert transaction.finish(report)['committed']
    assert service.project.clips()[0].gain == 2
