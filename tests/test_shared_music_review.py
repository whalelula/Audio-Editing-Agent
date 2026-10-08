"""The main branch retains legacy review alongside shared music evidence."""
from speech_agent.audio import Project
from speech_agent.execution import TurnContext
from test_music_tools import music


def test_transcription_history_coexists_with_legacy_review_and_completion(music):
    result = music.call('omni_music_transcribe', {
        'sample_id': music.project.original_sample_id, 'end_seconds': 1})
    music.perception.review = lambda *args, **kwargs: {
        'status': 'uncertain', 'evidence': ['Transcription alone cannot certify the request']}
    render = music.call('mixing_render', {})
    review = music.call('omni_review', {
        'render_id': render['render_id'], 'criteria': 'Preserve musical content'})
    report = music.call('workflow_finish', {
        'render_id': render['render_id'], 'summary': 'Retained uncertain review'})
    assert report['review']['review_id'] == review['review_id']
    assert report['review']['status'] == 'uncertain'
    assert 'evidence_ids' not in report
    reopened = TurnContext.load(music.context.directory)
    assert reopened.state['reviews'][-1]['review_id'] == review['review_id']
    assert result['observation_id'] in {
        row['observation_id'] for row in reopened.available_observations()}
    assert Project(music.project.root).midi(result['midi_id'])['notes']
