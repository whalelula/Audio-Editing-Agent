"""Real transcription validation checks observations rather than generated WAVs."""
import math


def validate(client, config, source, output):
    import soundfile as sf
    from speech_agent.audio.midi import canonical_notes
    result = client.music_transcribe(str(source), str(output))
    duration = sf.info(source).duration
    if (result.get('completion_status') != 'complete'
            or result.get('time_origin') != 'excerpt_seconds'
            or not math.isclose(result.get('coverage_seconds', -1), duration, abs_tol=1e-9)):
        raise ValueError('MuScriptor validation requires complete excerpt-local coverage')
    notes = canonical_notes(result['notes'], dict(start_seconds=0, end_seconds=duration))
    return {'result': result, 'note_checks': dict(note_count=len(notes),
        coverage_seconds=duration, time_origin='excerpt_seconds',
        scope='Finite bounded note estimates; not a transcription accuracy score')}
