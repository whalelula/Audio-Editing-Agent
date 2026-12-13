"""Validate the model response against the supplied recording and original decoded text."""
from speech_agent.models.moss_transcribe.runtime import MODEL_NAME, parse_segments


def validate(client, config, source, output):
    import soundfile as sf

    result = client.moss_transcribe(str(source), str(output))
    duration = sf.info(source).duration
    if result['model'] != MODEL_NAME or result['audio_seconds'] != duration:
        raise ValueError('MOSS validation requires the configured model and full source duration')
    if result['segments'] != parse_segments(result['raw_text'], duration):
        raise ValueError('MOSS segments differ from the decoded model output')
    return {'result': result, 'segment_count': len(result['segments'])}
