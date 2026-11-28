"""ACE operation validation, independent of PyTorch, audio IO and remote PE."""
from __future__ import annotations

import math
import re

from speech_agent.models.errors import InvalidModelRequest

OPERATIONS = {'text2music', 'cover', 'cover-nofsq', 'repaint', 'lego', 'extract', 'complete', 'flow_edit'}
TRACK_NAMES = {'woodwinds', 'brass', 'fx', 'synth', 'strings', 'percussion',
               'keyboard', 'guitar', 'bass', 'drums', 'backing_vocals', 'vocals'}
MUSIC_FIELDS = {'lyrics', 'instrumental', 'bpm', 'keyscale', 'timesignature', 'vocal_language'}
PARAMETERS = MUSIC_FIELDS | {'target_duration', 'reference_audio_path', 'source_description',
                            'source_lyrics', 'start', 'end', 'track_name', 'track_classes',
                            'strength', 'flow_conditioning'}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_operation(operation, source_duration, **arguments):
    """Validate caller controls and return them with the derived target duration.

    Edits accept no target_duration: repaint/lego extend through start/end instead.
    A negative start prepends audio; an end beyond the source appends audio.
    """
    if not isinstance(operation, str) or operation not in OPERATIONS:
        raise InvalidModelRequest('Unsupported ACE-Step operation')
    unknown = set(arguments) - PARAMETERS
    if unknown:
        raise InvalidModelRequest('Unknown ACE-Step parameters: ' + ', '.join(sorted(unknown)))
    args = {key: value for key, value in arguments.items() if value is not None}
    if operation == 'text2music':
        duration = args.get('target_duration')
        if source_duration is not None:
            raise InvalidModelRequest('text2music does not accept source audio; use reference_audio_path for style')
        if not finite(duration) or not 10 <= duration <= 600:
            raise InvalidModelRequest('target_duration must be finite and between 10 and 600 seconds')
    else:
        if not finite(source_duration) or not 0 < source_duration <= 600:
            raise InvalidModelRequest('Source duration must be positive and at most 600 seconds')
        if 'target_duration' in args:
            raise InvalidModelRequest('Editing does not accept target_duration; use repaint/lego start and end to extend')
        duration = source_duration
    if operation in {'repaint', 'lego'}:
        if operation == 'lego' and 'start' not in args and 'end' not in args:
            args.update(start=0.0, end=float(source_duration))
        start, end = args.get('start'), args.get('end')
        if not finite(start) or not finite(end) or end < 0 or start >= end:
            raise InvalidModelRequest('repaint/lego require finite start < end, with end >= 0')
        if start > source_duration:
            raise InvalidModelRequest('start must not leave a gap beyond the source')
        duration = max(source_duration, end) + max(0, -start)
        if duration > 600:
            raise InvalidModelRequest('Outpainting total duration must not exceed 600 seconds')
    elif 'start' in args or 'end' in args:
        raise InvalidModelRequest('start and end apply only to repaint/lego')
    if 'strength' in args:
        if operation not in {'cover', 'cover-nofsq'} or not finite(args['strength']) or not 0 <= args['strength'] <= 1:
            raise InvalidModelRequest('strength applies only to cover/cover-nofsq and must be between 0 and 1')
    if operation in {'extract', 'lego'}:
        if not isinstance(args.get('track_name'), str) or args['track_name'] not in TRACK_NAMES:
            raise InvalidModelRequest('extract/lego require one official track_name')
    elif 'track_name' in args:
        raise InvalidModelRequest('track_name applies only to extract/lego')
    if operation == 'complete':
        tracks = args.get('track_classes')
        if (not isinstance(tracks, list) or not tracks or
                any(not isinstance(t, str) or t not in TRACK_NAMES for t in tracks) or len(set(tracks)) != len(tracks)):
            raise InvalidModelRequest('complete requires distinct official track_classes')
    elif 'track_classes' in args:
        raise InvalidModelRequest('track_classes applies only to complete')
    if operation == 'flow_edit':
        if not isinstance(args.get('source_description'), str) or not args['source_description'].strip():
            raise InvalidModelRequest('flow_edit requires an actual source_description')
        args.setdefault('flow_conditioning', 'cover')
        if not isinstance(args['flow_conditioning'], str) or args['flow_conditioning'] not in {'text2music', 'cover', 'cover-nofsq'}:
            raise InvalidModelRequest('Unsupported flow_conditioning')
    elif 'flow_conditioning' in args or 'source_lyrics' in args:
        raise InvalidModelRequest('flow_conditioning and source_lyrics apply only to flow_edit')
    for field in ('lyrics', 'source_lyrics', 'source_description', 'vocal_language', 'reference_audio_path'):
        if field in args and not isinstance(args[field], str):
            raise InvalidModelRequest(f'{field} must be text')
    if 'instrumental' in args and not isinstance(args['instrumental'], bool):
        raise InvalidModelRequest('instrumental must be boolean')
    if args.get('instrumental') and args.get('lyrics', '').strip() not in ('', '[Instrumental]'):
        raise InvalidModelRequest('instrumental=true conflicts with supplied vocal lyrics')
    if 'bpm' in args and (not isinstance(args['bpm'], int) or isinstance(args['bpm'], bool) or not 30 <= args['bpm'] <= 300):
        raise InvalidModelRequest('bpm must be an integer between 30 and 300')
    if 'keyscale' in args and (not isinstance(args['keyscale'], str) or not re.fullmatch(r'[A-G][#b♯♭]? (major|minor)', args['keyscale'])):
        raise InvalidModelRequest('keyscale must be a musical key such as C major or F# minor')
    if 'timesignature' in args and args['timesignature'] not in ('2', '3', '4', '6'):
        raise InvalidModelRequest('timesignature must be 2, 3, 4 or 6 as text (official numerator format)')
    args['target_duration'] = float(duration)
    return args
