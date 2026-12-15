"""Validated, sample-accurate, temporary views of project audio."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path
import tempfile

import soundfile as sf


def wav_bytes(path):
    """Preserve WAV files and encode other supported project audio as float WAV."""
    if sf.info(path).format == 'WAV':
        return Path(path).read_bytes()
    samples, rate = sf.read(path, dtype='float32', always_2d=True)
    with BytesIO() as wav:
        sf.write(wav, samples, rate, format='WAV', subtype='FLOAT')
        return wav.getvalue()


@dataclass(frozen=True)
class AudioRegion:
    path: str
    identity: dict
    sample_rate: int
    frames: int
    start: int
    end: int

    @classmethod
    def create(cls, path, identity, start_seconds=None, end_seconds=None):
        info = sf.info(path)
        start = 0 if start_seconds is None else start_seconds
        end = info.duration if end_seconds is None else end_seconds
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (start, end)):
            raise ValueError('Audio range bounds must be finite numbers')
        if -0.05 <= start < 0:
            start = 0.0
        if info.duration < end <= info.duration + 0.5:
            end = info.duration
        if not 0 <= start < end <= info.duration:
            raise ValueError('Audio range must satisfy 0 <= start_seconds < end_seconds <= source duration')
        first, last = round(start * info.samplerate), round(end * info.samplerate)
        if first >= last:
            raise ValueError('Audio range must contain at least one frame after rounding to sample boundaries')
        return cls(path, identity, info.samplerate, info.frames, first, last)

    @property
    def duration(self):
        return (self.end - self.start) / self.sample_rate

    @property
    def full(self):
        return self.start == 0 and self.end == self.frames

    @property
    def observed(self):
        return self.identity | {'source_duration_seconds': self.frames / self.sample_rate,
                                'start_seconds': self.start / self.sample_rate,
                                'end_seconds': self.end / self.sample_rate,
                                'coverage_seconds': self.duration}

    def note(self, label='candidate'):
        return (f'\nThe {label} provided to the audio reader is an excerpt of the original source '
                f'[{self.start/self.sample_rate:.6f}, {self.end/self.sample_rate:.6f}) seconds '
                f'(original duration {self.frames/self.sample_rate:.6f}s). '
                f'Reader window times are excerpt-local: add {self.start/self.sample_rate:.6f}s '
                f'to obtain this {label} source timeline. State which timeline any textual timestamps use. '
                'Assess only real covered audio; do not infer events outside it.')

    @contextmanager
    def materialize(self):
        if self.full:
            yield self.path
            return
        with tempfile.TemporaryDirectory(prefix='speech-observe-') as directory:
            with sf.SoundFile(self.path) as source:
                source.seek(self.start)
                data = source.read(self.end - self.start, dtype='float32', always_2d=True)
            path = str(Path(directory) / 'region.wav')
            sf.write(path, data, self.sample_rate, subtype='FLOAT')
            yield path
