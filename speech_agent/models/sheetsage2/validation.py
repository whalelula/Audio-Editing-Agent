"""Real SheetSage2 transcription validation."""
import math
from pathlib import Path


def validate(client, config, source, output):
    result = client.sheetsage2_transcribe(
        str(source), str(output), melody_only=True, preset='default')
    score = Path(result['score_path']) if result.get('score_path') else None
    midi = Path(result['midi_path']) if result.get('midi_path') else None
    duration = result.get('metadata', {}).get('timing', {}).get('source_duration_seconds')
    if (not result.get('abc') or score is None or not score.is_file()
            or score.read_text(encoding='utf-8') != result['abc']):
        raise ValueError('SheetSage2 validation requires a matching ABC score artifact')
    if midi is None or not midi.is_file() or midi.stat().st_size == 0:
        raise ValueError('SheetSage2 validation requires a MIDI artifact')
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError('SheetSage2 validation requires post-transcription source timing')
    return {'result': result,
            'scope': 'One melody lead-sheet transcription; not an accuracy score'}
