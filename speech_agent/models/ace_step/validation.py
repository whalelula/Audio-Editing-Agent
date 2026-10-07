"""Real short ACE-Step instrumental generation with its normal PE path."""
from ..validation import check_audio


def validate(client, config, source, output):
    result = client.ace_step(None, 'Generate a short gentle instrumental piano melody, without vocals.',
                            str(output), operation='text2music', target_duration=10,
                            instrumental=True, seed=0)
    return {'result': result, 'audio_checks': [check_audio(result['audio_path'], sample_rate=48000,
                                                         channels=2, frames=10*48000)]}
