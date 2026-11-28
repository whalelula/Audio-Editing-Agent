"""Real short Stable Audio text-to-audio generation with its normal PE path."""
from ..validation import check_audio


def validate(client, config, source, output):
    result = client.stable_audio(None, 'Generate a short gentle rain sound, without speech or music.',
                                 str(output), operation='text_to_audio', target_duration=4, seed=0)
    return {'result': result, 'audio_checks': [check_audio(result['audio_path'], sample_rate=44100,
                                                         channels=2, frames=4*44100)]}
