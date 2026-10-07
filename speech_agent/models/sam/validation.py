"""Real SAM separation including retained candidates and target/residual contracts."""
import json
import math
from pathlib import Path
from ..validation import check_audio


def validate(client, config, source, output):
    import soundfile as sf
    result = client.separate(str(source), 'speech', str(output), seed=0)
    info = sf.info(source)
    frames = math.ceil(info.frames * 48000/info.samplerate)
    checks = [check_audio(result[key], sample_rate=48000, channels=1, frames=frames)
              for key in ('target_path', 'residual_path')]
    trace = json.loads(Path(result['trace_path']).read_text())
    count = config['sam'].get('reranking_candidates', 8)
    candidates = trace['candidate_records']
    if len(candidates) != count or trace['candidates'] != count:
        raise ValueError('SAM validation did not retain the configured candidate count')
    if trace['predict_spans'] != config['sam'].get('predict_spans', True):
        raise ValueError('SAM validation changed span prediction settings')
    if not all(Path(candidate[key]).is_file() for candidate in candidates
               for key in ('target_path', 'residual_path')):
        raise ValueError('SAM validation lost candidate audio')
    return {'result': result, 'audio_checks': checks,
            'candidate_count': count, 'candidate_audio_retained': True}
