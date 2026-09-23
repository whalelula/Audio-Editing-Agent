"""Deterministic playback transforms and float summing; never rewrite sources."""
from __future__ import annotations

import math
import subprocess
import numpy as np
from scipy.signal import resample_poly


def render_clip(clip, sample_rate: int, channels: int, *, ffmpeg_path=None) -> np.ndarray:
    clip.validate()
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
    if clip.envelope:
        points = np.asarray(clip.envelope)
        envelope = np.interp(np.arange(len(audio))/sample_rate, points[:, 0], points[:, 1])
        audio = audio * envelope[:, None]
    if not np.isfinite(audio).all():
        raise ValueError('DSP produced non-finite audio')
    return audio.astype(np.float32)


def render_project(project) -> np.ndarray:
    sr, channels = project.state['sample_rate'], project.state['channels']
    if sr is None or (not project.state['clips'] and project.original_sample_id is None):
        raise ValueError('Cannot render an empty project; add a generated asset to playback')
    # Check metadata before loading sources or allocating a timeline. A mistaken
    # seconds/milliseconds value must be a tool error, not an OOM kill.
    limits = project.state.get('render_limits', {})
    end_frames = []
    for record in project.state['clips'].values():
        source = project.state['assets'][record['source_id']]
        duration = (source['frames']/source['sample_rate']-record['source_offset'])/record['playback_rate']
        end_frames.append(round(record['position']*sr)+round(duration*sr))
    # Removing the sole element means silence, not an invalid zero-frame WAV.
    if end_frames:
        length = max(end_frames)
    else:
        original = project.state['assets'][project.original_sample_id]
        length = round(original['frames']/original['sample_rate']*sr)
    if length/sr > limits.get('max_duration_seconds', 600) or length*channels > limits.get('max_samples', 50_000_000):
        raise ValueError('Requested timeline exceeds configured render limit')
    output = np.zeros((length, channels), dtype=np.float64)
    mixer = project.state['mixer']
    for clip_id in project.state['clips']:
        clip = project.clip(clip_id)
        audio = render_clip(clip, sr, channels, ffmpeg_path=project.ffmpeg_path)
        gain = 1.0
        if mixer['enabled'] and clip.mixer_channel is not None:
            gain = mixer['channel_gains'][clip.mixer_channel]
        start = round(clip.position * sr)
        output[start:start+len(audio)] += audio * gain
    if mixer['enabled']:
        output *= mixer['master_gain']
    if not np.isfinite(output).all():
        raise ValueError('Mix contains non-finite samples')
    return output.astype(np.float32)
