"""Deterministic playback transforms and float summing; never rewrite sources."""
from __future__ import annotations

import math
import subprocess
from collections.abc import Iterable

from .types import AudioClip
import numpy as np
from scipy.signal import resample_poly


def render_clip(clip: AudioClip, sample_rate: int, channels: int, *, ffmpeg_path=None) -> np.ndarray:
    native_sr = clip.source.sample_rate
    offset = round(clip.source_offset * native_sr)
    audio = np.array(clip.source.data[offset:], dtype=np.float32, copy=True)
    expected = round(clip.duration * native_sr)
    if clip.playback_rate != 1 or clip.pitch_semitones != 0:
        if not ffmpeg_path:
            raise ValueError("Installed FFmpeg path is required for pitch/tempo DSP")
        # Rubber Band needs lookahead. Feed tail silence, flush, then retain the
        # mathematically defined playback span (otherwise pitch shifts lose tail).
        padding = max(1.0, clip.playback_rate * .25)
        filters = (f'apad=pad_dur={padding},rubberband=tempo={clip.playback_rate}:'
                   f'pitch={2 ** (clip.pitch_semitones / 12)}:channels=together,'
                   f'atrim=end_sample={expected}')
        result = subprocess.run([
            str(ffmpeg_path), '-v', 'error', '-f', 'f32le', '-ar', str(native_sr),
            '-ac', str(audio.shape[1]), '-i', 'pipe:0', '-af', filters,
            '-f', 'f32le', 'pipe:1'], input=audio.astype('<f4').tobytes(),
            capture_output=True, timeout=300)
        if result.returncode:
            raise RuntimeError(f'FFmpeg DSP failed: {result.stderr.decode(errors="replace")[-2000:]}')
        audio = np.frombuffer(result.stdout, dtype='<f4').reshape(-1, audio.shape[1]).copy()
        if len(audio) != expected:
            raise RuntimeError(f'DSP produced {len(audio)} frames; expected {expected}')
    if native_sr != sample_rate:
        divisor = math.gcd(native_sr, sample_rate)
        audio = resample_poly(audio, sample_rate//divisor, native_sr//divisor, axis=0).astype(np.float32)
    desired = round(clip.duration * sample_rate)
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
    return audio.astype(np.float32)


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
                 limits=None, ffmpeg_path=None) -> np.ndarray:
    """Mix explicit clips into a bounded output span, without project dependencies."""
    validate_output(sample_rate, channels, frame_count, limits)
    output = np.zeros((frame_count, channels), dtype=np.float64)
    for clip in clips:
        start = round(clip.position * sample_rate)
        if start + round(clip.duration * sample_rate) > frame_count:
            raise ValueError('Clip extends beyond output frame count')
        audio = render_clip(clip, sample_rate, channels, ffmpeg_path=ffmpeg_path)
        output[start:start+len(audio)] += audio
    if not np.isfinite(output).all():
        raise ValueError('Mix contains non-finite samples')
    return output.astype(np.float32)
