"""Real AuK editing using the configured Qwen transcription and DeepSeek PE."""
from speech_agent.perception.process import BoundedQwenPerception
from ..validation import check_audio


def validate(client, config, source, output):
    perception = BoundedQwenPerception({**config.get('qwen', {}), 'worker_log': str(output/'qwen.log')})
    try:
        transcript = perception.transcribe(source)
    finally:
        perception.close()
    result = client.edit(str(source), 'Change the emotion of the speech to happy.',
                         str(output), seed=0, transcript=transcript)
    return {'result': result, 'transcript': transcript,
            'audio_checks': [check_audio(result['edited_path'], sample_rate=24000, channels=1)]}
