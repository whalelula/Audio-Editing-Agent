"""JSONL worker for optional BeatThis inference; stdout is protocol only."""
from __future__ import annotations

from bisect import bisect_left
import json
import math
import os
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from speech_agent.models.errors import redact_secrets


def summarize(beats, downbeats, duration):
    """Validate model timestamps and label all timing information as estimates."""
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Audio duration must be positive and finite')
    beats = [float(value) for value in beats]
    downbeats = [float(value) for value in downbeats]
    for name, values in (('beats', beats), ('downbeats', downbeats)):
        if any(not math.isfinite(value) or value < 0 or value > duration for value in values):
            raise ValueError(f'Invalid {name}: timestamps must lie within the audio duration')
        if any(right <= left for left, right in zip(values, values[1:])):
            raise ValueError(f'Invalid {name}: timestamps must increase strictly')
    for value in downbeats:
        index = bisect_left(beats, value)
        if not any(abs(candidate - value) <= 1e-6 for candidate in beats[max(0, index - 1):index + 1]):
            raise ValueError('Invalid downbeats: every downbeat must also be a beat')
    intervals = [right - left for left, right in zip(beats, beats[1:])]
    bpm = 60 / median(intervals) if intervals else None
    if bpm is not None and not math.isfinite(bpm):
        raise ValueError('Invalid estimated tempo')
    return {
        'beats_seconds': beats, 'downbeats_seconds': downbeats,
        'estimated_bpm': bpm, 'duration_seconds': duration,
        'metadata': {
            'model': 'BeatThis', 'method': 'model_estimate', 'ground_truth': False,
            'device': 'cpu', 'tempo_method': '60 / median inter-beat interval',
            'note': 'Estimated beat and bar-start positions may be wrong, especially in short or rhythmically ambiguous audio.',
        },
    }


def execute_request(request, tracker=None):
    if request.get('op') != 'analyze':
        raise ValueError('Unsupported BeatThis operation')
    path = Path(request['path'])
    if not path.is_file():
        raise FileNotFoundError(f'Audio file does not exist: {path}')
    checkpoint = Path(request['checkpoint'])
    if not checkpoint.is_file():
        raise FileNotFoundError('BeatThis requires an existing local checkpoint; no automatic download')
    try:
        import soundfile as sf
        import torch
        from beat_this.inference import Audio2Beats
    except ImportError as exc:
        raise RuntimeError('BeatThis dependencies unavailable; configure beats.python with beat_this, torch and soundfile installed') from exc
    torch.set_num_threads(4)
    audio, sample_rate = sf.read(str(path), dtype='float32', always_2d=True)
    if len(audio) == 0 or sample_rate <= 0:
        raise ValueError('BeatThis requires nonempty audio')
    if tracker is None:
        tracker = Audio2Beats(checkpoint_path=str(checkpoint), device='cpu', float16=False, dbn=False)
    beats, downbeats = tracker(audio, sample_rate)
    return tracker, summarize(beats, downbeats, len(audio) / sample_rate)


def main():
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    tracker = None
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            tracker, result = execute_request(request, tracker)
            response = {'id': request['id'], 'ok': True, 'result': result}
        except Exception as exc:
            response = {'id': request.get('id'), 'ok': False,
                        'error': redact_secrets(f'{type(exc).__name__}: {exc}', {})}
        protocol.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + '\n')
        protocol.flush()


if __name__ == '__main__':
    main()
