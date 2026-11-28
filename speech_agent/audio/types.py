"""Immutable audio values and a shared, metadata-only playlist view."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Annotated, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, InstanceOf, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass


def playback_duration(source_duration: float, source_offset: float = 0,
                      source_end: float | None = None, playback_rate: float = 1) -> float:
    """Source-relative span shared by live clips and legacy metadata records."""
    end = source_duration if source_end is None else source_end
    return (end - source_offset) / playback_rate


@dataclass(frozen=True)
class AudioSample:
    data: np.ndarray
    sample_rate: int
    file_path: str | None = None
    sample_id: str = ''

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


class GainPoint(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False, extra='forbid')
    time: Annotated[float, Field(ge=0)]
    value: Annotated[float, Field(ge=0)]


@pydantic_dataclass(frozen=True, config=ConfigDict(
    strict=True, allow_inf_nan=False, validate_default=True, extra='forbid',
))
class AudioClip:
    source: InstanceOf[AudioSample]
    clip_id: str = ''
    position: Annotated[float, Field(ge=0)] = 0.0
    source_offset: Annotated[float, Field(ge=0)] = 0.0
    gain: Annotated[float, Field(ge=0)] = 1.0
    playback_rate: Annotated[float, Field(ge=.01, le=100)] = 1.0
    pitch_semitones: Annotated[float, Field(ge=-48, le=48)] = 0.0
    # Append to preserve the meaning of existing positional constructor calls.
    source_end: Annotated[float | None, Field(gt=0)] = None
    gain_automation: Annotated[tuple[GainPoint, ...], Field(strict=False)] = ()

    @model_validator(mode='after')
    def _validate_gain_automation(self) -> Self:
        if any(a.time >= b.time for a, b in zip(self.gain_automation, self.gain_automation[1:])):
            raise ValueError('Gain automation times must be strictly increasing')
        return self

    @property
    def duration(self) -> float:
        return playback_duration(self.source.duration, self.source_offset,
                                 self.source_end, self.playback_rate)

    @model_validator(mode='after')
    def _validate_source_offset(self) -> Self:
        if self.source_offset >= self.source.duration:
            raise ValueError('source_offset must be inside the source asset')
        if self.source_end is not None and not self.source_offset < self.source_end <= self.source.duration:
            raise ValueError('source_end must be after source_offset and within the source asset')
        sr = self.source.sample_rate
        end = len(self.source.data) if self.source_end is None else round(self.source_end * sr)
        if end <= round(self.source_offset * sr) or round(self.duration * sr) <= 0:
            raise ValueError('Source and processed spans must contain at least one frame')
        return self


class Playlist:
    """One persisted timeline. Clip records reference assets by ID, not audio arrays.

    This view owns no second copy of playback state. Project resolves its clip
    references to AudioClip objects only when the audio is needed.
    """

    def __init__(self, state: dict):
        self._state = state

    @staticmethod
    def new_state() -> dict:
        return dict(clips={}, sample_rate=None, channels=None, empty_duration=0.0)

    @property
    def clips(self) -> dict:
        return self._state['clips']

    @property
    def sample_rate(self) -> int | None:
        return self._state['sample_rate']

    @property
    def channels(self) -> int | None:
        return self._state['channels']

    @property
    def crossfades(self) -> list[dict]:
        return self._state.get('crossfades', [])

    def set_crossfades(self, crossfades: list[dict]) -> None:
        if crossfades:
            self._state['crossfades'] = crossfades
        else:
            self._state.pop('crossfades', None)

    def remove_clip_crossfades(self, clip_id: str) -> None:
        self.set_crossfades([fade for fade in self.crossfades
                             if clip_id not in (fade['out_clip_id'], fade['in_clip_id'])])

    def _clip_span(self, record: dict, assets: dict) -> tuple[int, int]:
        source = assets[record['source_id']]
        duration = playback_duration(source['frames'] / source['sample_rate'],
                                     record['source_offset'], record.get('source_end'),
                                     record['playback_rate'])
        start = round(record['position'] * self.sample_rate)
        return start, start + round(duration * self.sample_rate)

    def fade_lengths(self, clips: dict, crossfades: list[dict], assets: dict) -> dict[str, dict[str, int]]:
        """Resolve and validate head/tail lengths on the output frame grid."""
        lengths = {}
        for fade in crossfades:
            out_id, in_id = fade['out_clip_id'], fade['in_clip_id']
            a0, a1 = self._clip_span(clips[out_id], assets)
            b0, b1 = self._clip_span(clips[in_id], assets)
            if not a0 < b0 < a1 < b1:
                raise ValueError('Crossfade needs an outgoing tail overlapping an incoming head')
            overlap = a1 - b0
            if overlap < 2 or round(fade['duration_seconds'] * self.sample_rate) != overlap:
                raise ValueError('Crossfade duration must match the overlap of at least two frames')
            for clip_id, side, duration in ((out_id, 'out', a1-a0), (in_id, 'in', b1-b0)):
                ends = lengths.setdefault(clip_id, {})
                if side in ends or sum(ends.values()) + overlap > duration:
                    raise ValueError('Crossfades cannot share frames on the same clip')
                ends[side] = overlap
        return lengths

    def set_initial_format(self, source: AudioSample) -> None:
        if self.sample_rate is None:
            self._state.update(sample_rate=source.sample_rate, channels=source.channels)

    def remember_empty_duration(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Empty playback duration must be finite and nonnegative')
        self._state['empty_duration'] = seconds

    def frame_count(self, assets: dict) -> int:
        """Compute the output span from metadata before loading any source audio."""
        sr = self.sample_rate
        if sr is None:
            raise ValueError('Cannot render an empty playlist; add an asset to playback')
        if not isinstance(sr, int) or sr <= 0 or self.channels not in (1, 2):
            raise ValueError('Invalid playlist output format')
        if self.clips:
            length = max(self._clip_span(record, assets)[1] for record in self.clips.values())
        else:
            length = round(self._state['empty_duration'] * sr)
        if length <= 0:
            raise ValueError('Cannot render an empty playlist without initial audio')
        return length

    def snapshot(self) -> dict:
        return copy.deepcopy(self._state)
