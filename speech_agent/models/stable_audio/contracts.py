"""Shared Stable Audio input rules, independent of PyTorch and the API client."""
import math

from speech_agent.models.errors import InvalidModelRequest


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_operation(operation, source_duration, target_duration=None, strength=None, regions=None):
    if not isinstance(operation, str) or operation not in {'text_to_audio','audio_to_audio','inpaint','continuation'}:
        raise InvalidModelRequest('Unsupported Stable Audio operation')
    if operation == 'text_to_audio':
        if source_duration is not None or strength is not None or regions is not None:
            raise InvalidModelRequest('Generation does not accept source audio or editing parameters')
        duration=target_duration
    else:
        if not finite(source_duration) or not 0 < source_duration <= 380:
            raise InvalidModelRequest('Source duration must be positive and at most 380 seconds')
        if operation != 'continuation' and target_duration is not None and target_duration != source_duration:
            raise InvalidModelRequest('This editing mode preserves source duration')
        duration=target_duration if operation == 'continuation' else source_duration
        if operation == 'continuation' and (not finite(duration) or duration <= source_duration):
            raise InvalidModelRequest('Continuation target_duration must exceed source duration')
    if not finite(duration) or not 0 < duration <= 380:
        raise InvalidModelRequest('target_duration must be positive, finite and at most 380 seconds')
    if operation == 'audio_to_audio':
        if not finite(strength) or not 0 <= strength <= 1:
            raise InvalidModelRequest('audio_to_audio requires strength between 0 and 1')
    elif strength is not None:
        raise InvalidModelRequest('strength is only supported for audio_to_audio')
    if operation == 'inpaint':
        if not isinstance(regions,list) or not regions:
            raise InvalidModelRequest('inpaint requires nonempty regions')
        for region in regions:
            if not isinstance(region,dict) or set(region) != {'start','end'}:
                raise InvalidModelRequest('Each region must contain start and end')
            start,end=region['start'],region['end']
            if not finite(start) or not finite(end) or not 0 <= start < end <= source_duration:
                raise InvalidModelRequest('Each region must lie inside the source with start before end')
    elif regions is not None:
        raise InvalidModelRequest('regions are only supported for inpaint')
    return float(duration)
