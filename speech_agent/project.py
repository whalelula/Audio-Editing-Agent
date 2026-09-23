"""Persistent project state. Model outputs are assets; only planning edits clips."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
import copy
import json
import math
import os
import shutil
import threading
import time
import uuid

import numpy as np
import soundfile as sf


def new_id(prefix: str) -> str:
    return f'{prefix}_{uuid.uuid4().hex[:16]}'


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class AudioSample:
    data: np.ndarray
    sample_rate: int
    file_path: str | None = None
    sample_id: str = ''
    domain: str = 'speech'
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        array = np.array(self.data, dtype=np.float32, copy=True)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2 or not len(array) or array.shape[1] not in (1, 2):
            raise ValueError('AudioSample must contain nonempty mono or stereo audio')
        if self.sample_rate <= 0 or not np.isfinite(array).all():
            raise ValueError('Invalid sample rate or non-finite audio')
        array.flags.writeable = False
        object.__setattr__(self, 'data', array)

    @property
    def channels(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        return len(self.data) / self.sample_rate


@dataclass(frozen=True)
class AudioClip:
    source: AudioSample
    clip_id: str = ''
    position: float = 0.0
    source_offset: float = 0.0
    gain: float = 1.0
    playback_rate: float = 1.0
    pitch_semitones: float = 0.0
    envelope: tuple[tuple[float, float], ...] = ()
    mixer_channel: int | None = None

    @property
    def duration(self) -> float:
        return (self.source.duration - self.source_offset) / self.playback_rate

    def validate(self) -> None:
        for key in ('position', 'source_offset', 'gain', 'playback_rate', 'pitch_semitones'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{key} must be a finite number')
        if self.position < 0 or self.gain < 0:
            raise ValueError('position and gain must be nonnegative')
        if not 0 <= self.source_offset < self.source.duration:
            raise ValueError('source_offset must be inside the source asset')
        if not .01 <= self.playback_rate <= 100:
            raise ValueError('playback_rate must be between .01 and 100')
        if not -48 <= self.pitch_semitones <= 48:
            raise ValueError('pitch_semitones must be between -48 and 48')
        previous = -1.0
        for point in self.envelope:
            if len(point) != 2 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in point):
                raise ValueError('envelope points must be [time_seconds, amplitude]')
            t, gain = point
            if t <= previous or t < 0 or gain < 0:
                raise ValueError('envelope times must increase and gains must be nonnegative')
            previous = t
        if self.mixer_channel is not None and self.mixer_channel not in range(6):
            raise ValueError('mixer_channel must be 0..5 or null')


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.ffmpeg_path = None
        self.lock = threading.RLock()
        self.state = json.loads((self.root / 'project.json').read_text())
        if self.state.get('version') != 1:
            raise ValueError('Unsupported project version')

    @classmethod
    def create(cls, root: str | Path, audio_path: str | Path | None, instruction: str,
               render_limits=None, *, reference_audio: str | Path | None = None) -> Project:
        root = Path(root).resolve()
        if root.exists() and any(root.iterdir()):
            raise ValueError('Output project directory must be empty; existing files are never overwritten')
        # Validate before loading audio or creating the project.
        limits = render_limits or dict(max_duration_seconds=600, max_samples=50_000_000)
        for path in (audio_path, reference_audio):
            if path is not None:
                info = sf.info(path)
                if info.duration > limits['max_duration_seconds'] or info.frames*info.channels > limits['max_samples']:
                    raise ValueError('Input exceeds configured render limit')
                data, sr = sf.read(path, dtype='float32', always_2d=True)
                AudioSample(data, sr)
        root.mkdir(parents=True, exist_ok=True)
        for name in ('assets', 'renders', 'events', 'work', 'logs'):
            (root / name).mkdir(exist_ok=True)
        state = dict(version=1, instruction=instruction, assets={}, clips={},
                     original_sample_id=None, reference_sample_id=None,
                     sample_rate=None, channels=None, render_limits=limits,
                     mixer=dict(enabled=False, channel_gains=[1.0]*6, master_gain=1.0),
                     run=dict(corrections_used=0, engine_attempts={}, reviews=[], renders=[],
                              status='pending', tool_calls=0))
        write_json(root / 'project.json', state)
        result = cls(root)
        if audio_path is not None:
            sample = result.import_asset(audio_path, {'engine': 'input'})
            result.state['original_sample_id'] = sample.sample_id
            result.add_clip(sample.sample_id)
        if reference_audio is not None:
            reference = result.import_asset(reference_audio, {'engine': 'reference'})
            result.state['reference_sample_id'] = reference.sample_id
        result.save('project_created')
        return result

    @property
    def original_sample_id(self) -> str | None:
        return self.state['original_sample_id']

    def snapshot(self) -> dict:
        with self.lock:
            return copy.deepcopy(self.state)

    def save(self, action: str, details: dict | None = None) -> None:
        with self.lock:
            write_json(self.root / 'project.json', self.state)
            event = dict(time=time.time(), action=action, details=details or {})
            write_json(self.root / 'events' / f'{time.time_ns()}_{new_id("e")}.json', event)

    def import_asset(self, path: str | Path, provenance: dict | None = None) -> AudioSample:
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        sample = AudioSample(data, sr)
        sample_id = new_id('sample')
        # Preserve imported bytes and layout; model-generated assets already use WAV.
        suffix = Path(path).suffix.lower() or '.wav'
        destination = self.root / 'assets' / (sample_id + suffix)
        shutil.copyfile(path, destination)
        record = dict(sample_id=sample_id, file_path=str(destination.relative_to(self.root)),
                      sample_rate=sr, frames=len(data), channels=sample.channels,
                      domain='speech', provenance=copy.deepcopy(provenance or {}))
        with self.lock:
            if self.state['sample_rate'] is None and record['provenance'].get('engine') != 'reference':
                self.state.update(sample_rate=sr, channels=sample.channels)
            self.state['assets'][sample_id] = record
            self.save('asset_imported', record)
        return self.sample(sample_id)

    def sample(self, sample_id: str) -> AudioSample:
        record = self.state['assets'][sample_id]
        path = self.root / record['file_path']
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        return AudioSample(data, sr, str(path), sample_id, record['domain'], copy.deepcopy(record['provenance']))

    def clip(self, clip_id: str) -> AudioClip:
        record = copy.deepcopy(self.state['clips'][clip_id])
        source = self.sample(record.pop('source_id'))
        record['envelope'] = tuple(tuple(p) for p in record.get('envelope', []))
        return AudioClip(source=source, **record)

    def clips(self) -> list[AudioClip]:
        return [self.clip(key) for key in self.state['clips']]

    @staticmethod
    def _clip_record(clip: AudioClip) -> dict:
        record = {key: getattr(clip, key) for key in (
            'clip_id', 'position', 'source_offset', 'gain', 'playback_rate',
            'pitch_semitones', 'envelope', 'mixer_channel')}
        record['envelope'] = [list(point) for point in clip.envelope]
        record['source_id'] = clip.source.sample_id
        return record

    def add_clip(self, source_id: str, **properties) -> AudioClip:
        clip = AudioClip(source=self.sample(source_id), clip_id=new_id('clip'), **properties)
        clip.validate()
        with self.lock:
            self.state['clips'][clip.clip_id] = self._clip_record(clip)
            self.save('clip_added', {'clip_id': clip.clip_id})
        return clip

    def update_clip(self, clip_id: str, **properties) -> AudioClip:
        allowed = {'source_id', 'position', 'source_offset', 'gain', 'playback_rate', 'pitch_semitones', 'envelope'}
        if set(properties) - allowed:
            raise ValueError(f'Read-only or unsupported clip attributes: {sorted(set(properties)-allowed)}')
        with self.lock:
            clip = self.clip(clip_id)
            if 'source_id' in properties:
                properties['source'] = self.sample(properties.pop('source_id'))
            if 'envelope' in properties:
                properties['envelope'] = tuple(tuple(p) for p in properties['envelope'])
            updated = replace(clip, **properties)
            updated.validate()
            self.state['clips'][clip_id] = self._clip_record(updated)
            self.save('clip_updated', {'clip_id': clip_id, 'attributes': list(properties)})
        return updated

    def remove_clip(self, clip_id: str) -> None:
        with self.lock:
            del self.state['clips'][clip_id]
            self.save('clip_removed', {'clip_id': clip_id})

    def replace_clip(self, clip_id: str, source_ids: list[str]) -> list[AudioClip]:
        """One atomic arrangement change; original asset remains in the library."""
        with self.lock:
            old = self.clip(clip_id)
            replacements = [replace(old, source=self.sample(s), clip_id=new_id('clip')) for s in source_ids]
            for clip in replacements:
                clip.validate()
            del self.state['clips'][clip_id]
            for clip in replacements:
                self.state['clips'][clip.clip_id] = self._clip_record(clip)
            self.save('clip_replaced', {'old_clip_id': clip_id, 'source_ids': source_ids})
            return replacements

    def export(self) -> dict:
        from .dsp import render_project
        with self.lock:
            audio = render_project(self)
            render_id = new_id('render')
            path = self.root / 'renders' / f'{render_id}.wav'
            sf.write(path, audio, self.state['sample_rate'], subtype='FLOAT')
            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            record = dict(render_id=render_id, path=str(path), frames=len(audio),
                          sample_rate=self.state['sample_rate'], channels=self.state['channels'],
                          peak=peak, over_full_scale=peak > 1, clips=copy.deepcopy(self.state['clips']))
            self.state['run']['renders'].append(record)
            self.save('rendered', record)
            return record
