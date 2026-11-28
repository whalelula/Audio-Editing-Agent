"""Persistent audio assets, playback and exports, independent of execution."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import copy
import json
import math
import os
import shutil
import threading
import time

import numpy as np
import soundfile as sf

from .types import AudioSample, AudioClip, Playlist
from .storage import new_id, write_json


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.ffmpeg_path = None
        self.lock = threading.RLock()
        self.state = json.loads((self.root / 'project.json').read_text())
        if self.state.get('version') != 6:
            raise ValueError(f"Unsupported project version {self.state.get('version')}. "
                             'Create a new project; old projects are not migrated.')

    @classmethod
    def create(cls, root: str | Path, audio_path: str | Path | None = None,
               render_limits=None, *, reference_audio: str | Path | None = None) -> Project:
        root = Path(root).resolve()
        if root.exists() and any(root.iterdir()):
            raise ValueError('Output project directory must be empty; existing files are never overwritten')
        # Validate before loading audio or creating the project.
        limits = render_limits or dict(max_duration_seconds=600, max_samples=60_000_000)
        for path in (audio_path, reference_audio):
            if path is not None:
                info = sf.info(path)
                if info.duration > limits['max_duration_seconds'] or info.frames*info.channels > limits['max_samples']:
                    raise ValueError('Input exceeds configured render limit')
                data, sr = sf.read(path, dtype='float32', always_2d=True)
                AudioSample(data, sr)
        root.mkdir(parents=True, exist_ok=True)
        for name in ('assets', 'midi', 'renders', 'events', 'work', 'logs'):
            (root / name).mkdir(exist_ok=True)
        state = dict(version=6, assets={}, midi_assets={}, playlist=Playlist.new_state(),
                     original_sample_id=None, reference_sample_id=None,
                     render_limits=limits)
        write_json(root / 'project.json', state)
        result = cls(root)
        if audio_path is not None:
            sample = result.import_asset(audio_path)
            result.state['original_sample_id'] = sample.sample_id
        if reference_audio is not None:
            reference = result.import_asset(reference_audio)
            result.state['reference_sample_id'] = reference.sample_id
        result.state['attachment_sample_ids'] = result.attachment_sample_ids
        result.save('project_created')
        return result

    @property
    def attachment_sample_ids(self) -> dict[str, str]:
        """User-visible input order. Private projects retain labels even for a subset."""
        if 'attachment_sample_ids' in self.state:
            return self.state['attachment_sample_ids']
        # The two import slots also record attachment order in existing v6 projects.
        slots = (self.original_sample_id, self.state['reference_sample_id'])
        return {f'audio{i}': sid for i, sid in enumerate((sid for sid in slots if sid), 1)}

    @property
    def original_sample_id(self) -> str | None:
        return self.state['original_sample_id']

    @property
    def playlist(self) -> Playlist:
        # Resolve the current state every time: a failed turn replaces state.
        return Playlist(self.state['playlist'])

    def snapshot(self) -> dict:
        with self.lock:
            return copy.deepcopy(self.state)

    def save(self, action: str, details: dict | None = None) -> None:
        with self.lock:
            write_json(self.root / 'project.json', self.state)
            event = dict(time=time.time(), action=action, details=details or {})
            write_json(self.root / 'events' / f'{time.time_ns()}_{new_id("e")}.json', event)

    def import_asset(self, path: str | Path) -> AudioSample:
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        sample = AudioSample(data, sr)
        sample_id = new_id('sample')
        # Preserve imported bytes and layout; model-generated assets already use WAV.
        suffix = Path(path).suffix.lower() or '.wav'
        destination = self.root / 'assets' / (sample_id + suffix)
        shutil.copyfile(path, destination)
        record = dict(sample_id=sample_id, file_path=str(destination.relative_to(self.root)),
                      sample_rate=sr, frames=len(data), channels=sample.channels)
        with self.lock:
            self.state['assets'][sample_id] = record
            self.save('asset_imported', record)
        return self.sample(sample_id)

    def sample(self, sample_id: str) -> AudioSample:
        record = self.state['assets'][sample_id]
        path = self.root / record['file_path']
        data, sr = sf.read(path, dtype='float32', always_2d=True)
        return AudioSample(data, sr, str(path), sample_id)

    def add_midi(self, notes, *, observed, model, parameters, warnings=None, cache_key=None):
        """Publish immutable derived files only after validation and both writes."""
        from . import midi
        observed = midi.validate_observed(observed)
        if 'sample_id' in observed:
            source = self.state['assets'].get(observed['sample_id'])
            if source is None:
                raise ValueError('MIDI sample_id is not a project asset')
            frames, sr = source['frames'], source['sample_rate']
        else:
            identifier = observed['render_id']
            if Path(identifier).name != identifier:
                raise ValueError('Invalid render_id')
            path = self.root / 'renders' / f'{identifier}.wav'
            if not path.is_file():
                raise ValueError('MIDI render_id is not a project render')
            info = sf.info(path)
            frames, sr = info.frames, info.samplerate
        if not math.isclose(observed['source_duration_seconds'], frames / sr, abs_tol=1e-9):
            raise ValueError('Observed duration does not describe the project source')
        for key in ('start_seconds', 'end_seconds'):
            if not math.isclose(observed[key] * sr, round(observed[key] * sr), abs_tol=1e-6):
                raise ValueError('Observed interval must use source frame boundaries')
        canonical = midi.canonical_notes(notes, observed)
        if warnings is not None and (not isinstance(warnings, list) or any(not isinstance(w, str) for w in warnings)):
            raise ValueError('warnings must be a list of strings')
        if cache_key is not None and (not isinstance(cache_key, str) or not cache_key):
            raise ValueError('cache_key must be a nonempty string or None')
        if not isinstance(parameters, dict):
            raise ValueError('parameters must be a record')
        notices = list(warnings or []) + [midi.ESTIMATE_WARNING]
        if any(n['is_drum'] for n in canonical):
            notices.append('Drum ends use a synthetic 50ms duration, clipped to the observed end; not measured duration.')
        identifier = new_id('midi')
        record = dict(midi_id=identifier, notes_path=f'midi/{identifier}.json',
                      midi_path=f'midi/{identifier}.mid', observed=observed,
                      model=copy.deepcopy(model), parameters=copy.deepcopy(parameters),
                      warnings=notices, cache_key=cache_key,
                      summary=midi.midi_summary({'notes': canonical}))
        json.dumps(record, allow_nan=False)
        encoded = midi.serialize_midi(canonical)
        with self.lock:
            write_json(self.root / record['notes_path'], canonical)
            destination = self.root / record['midi_path']
            temporary = destination.with_suffix('.mid.tmp')
            with temporary.open('xb') as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            self.state['midi_assets'][identifier] = record
            self.save('midi_added', {'midi_id': identifier})
        return copy.deepcopy(record)

    def midi(self, midi_id):
        with self.lock:
            record = copy.deepcopy(self.state['midi_assets'][midi_id])
            record['notes'] = json.loads((self.root / record['notes_path']).read_text())
            return record

    def find_midi(self, cache_key):
        if not isinstance(cache_key, str) or not cache_key:
            raise ValueError('cache_key must be a nonempty string')
        with self.lock:
            for record in reversed(list(self.state['midi_assets'].values())):
                if record.get('cache_key') == cache_key:
                    return self.midi(record['midi_id'])
        return None

    def clip(self, clip_id: str) -> AudioClip:
        record = copy.deepcopy(self.playlist.clips[clip_id])
        source = self.sample(record.pop('source_id'))
        return AudioClip(source=source, **record)

    def clips(self) -> list[AudioClip]:
        return [self.clip(key) for key in self.playlist.clips]

    @staticmethod
    def _clip_record(clip: AudioClip) -> dict:
        record = {key: getattr(clip, key) for key in (
            'clip_id', 'position', 'source_offset', 'gain', 'playback_rate',
            'pitch_semitones', 'source_end')}
        record['source_id'] = clip.source.sample_id
        if clip.gain_automation:
            record['gain_automation'] = [point.model_dump() for point in clip.gain_automation]
        return record

    def set_clip_automation(self, clip_id: str, parameter: str, points: list[dict]) -> AudioClip:
        if parameter != 'gain':
            raise ValueError('Only gain automation is supported')
        if not isinstance(points, list):
            raise ValueError('Gain automation points must be an array')
        with self.lock:
            updated = replace(self.clip(clip_id), gain_automation=points)
            self.playlist.clips[clip_id] = self._clip_record(updated)
            self.save('clip_automation_set', {'clip_id': clip_id, 'parameter': parameter})
            return updated

    def set_crossfade(self, out_clip_id: str, in_clip_id: str, duration_seconds: float | None,
                      curve: str = 'equal_power') -> dict | None:
        if out_clip_id == in_clip_id:
            raise ValueError('A crossfade requires two distinct clips')
        if curve != 'equal_power':
            raise ValueError('Only equal_power crossfades are supported')
        with self.lock:
            playlist = self.playlist
            for clip_id in (out_clip_id, in_clip_id):
                if clip_id not in playlist.clips:
                    raise KeyError(clip_id)
            pairs = {(f['out_clip_id'], f['in_clip_id']): f for f in playlist.crossfades}
            pair = (out_clip_id, in_clip_id)
            details = dict(out_clip_id=out_clip_id, in_clip_id=in_clip_id,
                           duration_seconds=duration_seconds, curve=curve)
            if duration_seconds is None:
                pairs.pop(pair, None)
            else:
                if (isinstance(duration_seconds, bool) or not isinstance(duration_seconds, (int, float))
                        or not math.isfinite(duration_seconds) or duration_seconds <= 0):
                    raise ValueError('Crossfade duration must be finite and positive')
                pairs[pair] = details
            crossfades = list(pairs.values())
            playlist.fade_lengths(playlist.clips, crossfades, self.state['assets'])
            playlist.set_crossfades(crossfades)
            self.save('crossfade_set', details)
            return details.copy() if duration_seconds is not None else None

    def add_clip(self, source_id: str, **properties) -> AudioClip:
        clip = AudioClip(source=self.sample(source_id), clip_id=new_id('clip'), **properties)
        with self.lock:
            self._validate_clip_output(clip)
            self.playlist.set_initial_format(clip.source)
            self.playlist.clips[clip.clip_id] = self._clip_record(clip)
            self.save('clip_added', {'clip_id': clip.clip_id})
        return clip

    def _validate_clip_output(self, clip: AudioClip) -> None:
        sample_rate = self.playlist.sample_rate
        if sample_rate is None:
            sample_rate = clip.source.sample_rate
        if round(clip.duration * sample_rate) <= 0:
            raise ValueError('Clip must contain at least one output frame at the Playlist sample rate')

    def update_clip(self, clip_id: str, **properties) -> AudioClip:
        allowed = {'source_id', 'position', 'source_offset', 'source_end', 'gain', 'playback_rate', 'pitch_semitones'}
        if set(properties) - allowed:
            raise ValueError(f'Read-only or unsupported clip attributes: {sorted(set(properties)-allowed)}')
        with self.lock:
            clip = self.clip(clip_id)
            if 'source_id' in properties:
                properties['source'] = self.sample(properties.pop('source_id'))
            updated = replace(clip, **properties)
            self._validate_clip_output(updated)
            playlist = self.playlist
            record = self._clip_record(updated)
            if updated.source.sample_id != clip.source.sample_id:
                playlist.remove_clip_crossfades(clip_id)
            elif playlist.crossfades:
                playlist.fade_lengths(playlist.clips | {clip_id: record}, playlist.crossfades,
                                      self.state['assets'])
            playlist.clips[clip_id] = record
            self.save('clip_updated', {'clip_id': clip_id, 'attributes': list(properties)})
        return updated

    def remove_clip(self, clip_id: str) -> None:
        with self.lock:
            del self.playlist.clips[clip_id]
            self.playlist.remove_clip_crossfades(clip_id)
            self.save('clip_removed', {'clip_id': clip_id})

    def replace_clip(self, clip_id: str, source_ids: list[str]) -> list[AudioClip]:
        """One atomic arrangement change; original asset remains in the library."""
        with self.lock:
            old = self.clip(clip_id)
            replacements = [replace(old, source=self.sample(s), clip_id=new_id('clip')) for s in source_ids]
            for clip in replacements:
                self._validate_clip_output(clip)
            del self.playlist.clips[clip_id]
            self.playlist.remove_clip_crossfades(clip_id)
            for clip in replacements:
                self.playlist.clips[clip.clip_id] = self._clip_record(clip)
            self.save('clip_replaced', {'old_clip_id': clip_id, 'source_ids': source_ids})
            return replacements

    def render(self, *, dsp_process=None) -> np.ndarray:
        from .dsp import render_clips, validate_output
        with self.lock:
            playlist = self.playlist
            length = playlist.frame_count(self.state['assets'])
            limits = self.state.get('render_limits', {})
            # Bound metadata before loading any source audio.
            validate_output(playlist.sample_rate, playlist.channels, length, limits)
            clips = (self.clip(clip_id) for clip_id in playlist.clips)
            fades = playlist.fade_lengths(playlist.clips, playlist.crossfades, self.state['assets'])
            return render_clips(clips, playlist.sample_rate, playlist.channels,
                                frame_count=length, fade_lengths=fades, limits=limits, ffmpeg_path=self.ffmpeg_path,
                                dsp_process=dsp_process)

    def export(self, *, dsp_process=None) -> dict:
        with self.lock:
            audio = self.render(dsp_process=dsp_process)
            if dsp_process is not None:
                dsp_process.check_cancelled()
            render_id = new_id('render')
            path = self.root / 'renders' / f'{render_id}.wav'
            sf.write(path, audio, self.playlist.sample_rate, subtype='FLOAT')
            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            record = dict(render_id=render_id, path=str(path), frames=len(audio),
                          sample_rate=self.playlist.sample_rate, channels=self.playlist.channels,
                          peak=peak, over_full_scale=peak > 1, playlist=self.playlist.snapshot())
            self.save('rendered', record)
            return record
