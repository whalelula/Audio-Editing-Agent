"""Real YuE2 generation validation using the configured DeepSeek PE path."""

from speech_agent.models.validation import check_audio


def validate(client, config, source, output):
    result = client.yue2_generate(
        'Solo acoustic piano, gentle and sparse, pure instrumental without vocals',
        str(output), cot='full', instrumental=True, seed=831001)
    audio = check_audio(result['audio_path'], sample_rate=48000, channels=2)
    return {'result': result, 'audio': audio,
            'scope': 'One official symbolic-planning PE generation; not a quality score'}
