"""Project completion retains review alongside historical music evidence."""
from audio_scenarios import rendered_mix
from speech_agent.audio import Project
from speech_agent.execution import TurnContext
from test_music_tools import historic_transcription, music


def test_transcription_history_coexists_with_legacy_review_and_completion(music, historic_transcription):
    render = rendered_mix(music)
    music.context.record_review({'turn_id': music.context.id, 'render_id': render['render_id'], 'status': 'uncertain', 'criteria': 'Preserve musical content'})
    report = music.call('workflow_finish', {
        'render_id': render['render_id'], 'summary': 'Retained uncertain review'})
    assert report['review']['render_id'] == render['render_id']
    assert report['review']['status'] == 'uncertain'
    assert 'evidence_ids' not in report
    reopened = TurnContext.load(music.context.directory)
    assert reopened.state['reviews'][-1]['render_id'] == render['render_id']
    assert historic_transcription['observation_id'] in {
        row['observation_id'] for row in reopened.available_observations()}
    assert Project(music.project.root).midi(historic_transcription['midi_id'])['notes']
