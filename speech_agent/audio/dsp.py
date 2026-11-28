"""Deterministic playback transforms and float summing; never rewrite sources."""
from __future__ import annotations

import math
from collections.abc import Iterable

from .types import AudioClip, AudioSample
from .process import DSPProcess
import numpy as np
from scipy.signal import resample_poly


def process_sample(source: AudioSample, *, source_offset=0, source_end=None, gain=1,
                   playback_rate=1, pitch_semitones=0, sample_rate=None, channels=None,
                   ffmpeg_path=None, limits=None, dsp_process=None) -> np.ndarray:
    """Transform a source span; standalone and identical for assets and playback."""
    process = dsp_process or DSPProcess()
    process.check_cancelled()
    clip = AudioClip(source, source_offset=source_offset, source_end=source_end, gain=gain,
                     playback_rate=playback_rate, pitch_semitones=pitch_semitones)
    native_sr = source.sample_rate
    sample_rate = native_sr if sample_rate is None else sample_rate
    channels = source.channels if channels is None else channels
    offset = round(clip.source_offset * native_sr)
    end = len(source.data) if source_end is None else round(source_end * native_sr)
    expected = round(clip.duration * native_sr)
    desired = round(clip.duration * sample_rate)
    validate_output(native_sr, source.channels, expected, limits)
    validate_output(sample_rate, channels, desired, limits)
    audio = np.array(source.data[offset:end], dtype=np.float32, copy=True)
    if clip.playback_rate != 1 or clip.pitch_semitones != 0:
        if not ffmpeg_path:
            raise ValueError("Installed FFmpeg path is required for pitch/tempo DSP")
        # Rubber Band needs lookahead. Feed tail silence, flush, then retain the
        # mathematically defined playback span (otherwise pitch shifts lose tail).
        padding = max(1.0, clip.playback_rate * .25)
        filters = (f'apad=pad_dur={padding},rubberband=tempo={clip.playback_rate}:'
                   f'pitch={2 ** (clip.pitch_semitones / 12)}:channels=together,'
                   f'atrim=end_sample={expected}')
        result = process.run([
            str(ffmpeg_path), '-v', 'error', '-f', 'f32le', '-ar', str(native_sr),
            '-ac', str(audio.shape[1]), '-i', 'pipe:0', '-af', filters,
            '-f', 'f32le', 'pipe:1'], input=audio.astype('<f4').tobytes(),
            timeout=300)
        if result.returncode:
            raise RuntimeError(f'FFmpeg DSP failed: {result.stderr.decode(errors="replace")[-2000:]}')
        audio = np.frombuffer(result.stdout, dtype='<f4').reshape(-1, audio.shape[1]).copy()
        if len(audio) != expected:
            raise RuntimeError(f'DSP produced {len(audio)} frames; expected {expected}')
    if native_sr != sample_rate:
        divisor = math.gcd(native_sr, sample_rate)
        audio = resample_poly(audio, sample_rate//divisor, native_sr//divisor, axis=0).astype(np.float32)
    if len(audio) > desired:
        audio = audio[:desired]
    elif len(audio) < desired:
        audio = np.pad(audio, ((0, desired-len(audio)), (0, 0)))
    if audio.shape[1] != channels:
        if audio.shape[1] == 1:
            audio = np.repeat(audio, channels, axis=1)
        elif channels == 1:
            audio = audio.mean(axis=1, keepdims=True)
        else:
            raise ValueError('Unsupported channel conversion')
    if clip.gain != 1:
        audio = audio * clip.gain
    if not np.isfinite(audio).all():
        raise ValueError('DSP produced non-finite audio')
    process.check_cancelled()
    return audio.astype(np.float32)


def render_clip(clip: AudioClip, sample_rate: int, channels: int, *, ffmpeg_path=None,
                limits=None, dsp_process=None) -> np.ndarray:
    audio = process_sample(clip.source, source_offset=clip.source_offset, source_end=clip.source_end,
                           gain=clip.gain, playback_rate=clip.playback_rate,
                           pitch_semitones=clip.pitch_semitones, sample_rate=sample_rate,
                           channels=channels, ffmpeg_path=ffmpeg_path, limits=limits,
                           dsp_process=dsp_process)
    if clip.gain_automation:
        times = [point.time for point in clip.gain_automation]
        values = [point.value for point in clip.gain_automation]
        envelope = np.interp(np.arange(len(audio)) / sample_rate, times, values)
        audio *= envelope[:, None]
        if not np.isfinite(audio).all():
            raise ValueError('Gain automation produced non-finite audio')
    return audio


def validate_output(sample_rate: int, channels: int, frame_count: int, limits=None) -> None:
    if not isinstance(sample_rate, int) or sample_rate <= 0 or channels not in (1, 2):
        raise ValueError('Invalid output format')
    if not isinstance(frame_count, int) or frame_count <= 0:
        raise ValueError('Output frame count must be positive')
    limits = limits or {}
    if (frame_count / sample_rate > limits.get('max_duration_seconds', 600)
            or frame_count * channels > limits.get('max_samples', 60_000_000)):
        raise ValueError('Requested timeline exceeds configured render limit')


def render_clips(clips: Iterable[AudioClip], sample_rate: int, channels: int, *, frame_count: int,
                 fade_lengths: dict[str, dict[str, int]] | None = None, limits=None,
                 ffmpeg_path=None, dsp_process=None) -> np.ndarray:
    """Mix explicit clips into a bounded output span, without project dependencies."""
    process = dsp_process or DSPProcess()
    process.check_cancelled()
    validate_output(sample_rate, channels, frame_count, limits)
    fade_lengths = fade_lengths or {}
    output = np.zeros((frame_count, channels), dtype=np.float64)
    for clip in clips:
        start = round(clip.position * sample_rate)
        if start + round(clip.duration * sample_rate) > frame_count:
            raise ValueError('Clip extends beyond output frame count')
        audio = render_clip(clip, sample_rate, channels, ffmpeg_path=ffmpeg_path, limits=limits,
                            dsp_process=process)
        for side, frames in fade_lengths.get(clip.clip_id, {}).items():
            gain = np.sin(np.linspace(0, np.pi / 2, frames))
            if side == 'in':
                audio[:frames] *= gain[:, None]
            else:
                audio[-frames:] *= gain[::-1, None]
        output[start:start+len(audio)] += audio
    if not np.isfinite(output).all():
        raise ValueError('Mix contains non-finite samples')
    process.check_cancelled()
    return output.astype(np.float32)
