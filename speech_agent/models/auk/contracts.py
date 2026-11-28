"""AuK task boundaries."""

from speech_agent.models.errors import InvalidModelRequest


def validate_edit_task(task_type, operation='edit'):
    if task_type in {'speed_edit', 'volume_edit', 'pitch_edit'}:
        raise InvalidModelRequest(f'{task_type} belongs to playing DSP, not editing')
    if task_type in {'separate_speech', 'extract_vocals'}:
        raise InvalidModelRequest(f'{task_type} belongs to sam-separation-tool')
    allowed = {'content_edit', 'emotion_edit', 'voice_edit', 'accent_edit',
               'nonverbal_edit', 'whisper_edit', 'enhance_speech', 'improve_quality'}
    if operation == 'edit' and task_type in allowed:
        return
    if operation in {'instruct_tts', 'zero_shot_tts'} and task_type == operation:
        return
    raise InvalidModelRequest(f'PE task {task_type} does not match requested input role {operation}')
