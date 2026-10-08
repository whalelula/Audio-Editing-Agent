"""Official streaming transcription with excerpt-local, unquantized note estimates."""
from __future__ import annotations

import json
import math
from pathlib import Path
import uuid

from .contracts import SOURCE_REVISION, validate_request

WINDOW_SECONDS = 5
ESTIMATE_WARNING = ('Notes, pitches, timing and instrument groups are model estimates; '
                    'velocity, pedal and pitch bend are not predicted.')


def collect_events(events, duration, program_for_instrument, *, total_windows=None):
    """Pair official event records without breaking ties across 5s windows.

    Final Progress precedes decoder.finish(): ends thereafter are synthetic.
    RuntimeError from strict EOS retains only fully completed-window coverage.
    The small structural adapter avoids importing Torch in the agent process.
    """
    total = math.ceil(duration/WINDOW_SECONDS) if total_windows is None else total_windows
    completed = 0
    open_notes, paired, seen = {}, [], set()
    error = None
    try:
        for event in events:
            if hasattr(event, 'completed') and hasattr(event, 'total'):
                if (type(event.completed) is not int or type(event.total) is not int
                        or event.total != total or not completed <= event.completed <= total):
                    raise ValueError('Invalid MuScriptor progress sequence')
                completed = event.completed
            elif hasattr(event, 'start_event') and hasattr(event, 'end_time'):
                start = open_notes.pop(event.start_event.index, None)
                if start is None:
                    raise ValueError('Unpaired MuScriptor note end')
                if not math.isfinite(event.end_time):
                    raise ValueError('Nonfinite MuScriptor note end')
                paired.append((start, event.end_time, completed == total))
            elif all(hasattr(event, key) for key in ('index', 'start_time', 'pitch', 'instrument')):
                if event.index in seen or not math.isfinite(event.start_time):
                    raise ValueError('Invalid MuScriptor note start')
                if type(event.pitch) is not int or not 0 <= event.pitch <= 127:
                    raise ValueError('Invalid MuScriptor pitch')
                seen.add(event.index)
                open_notes[event.index] = event
            else:
                raise ValueError('Unknown MuScriptor event')
    except RuntimeError as exc:
        error = str(exc)
    complete = completed == total and error is None and not open_notes
    coverage = duration if complete else min(duration, completed*WINDOW_SECONDS)
    if not complete and error is None:
        error = 'MuScriptor stream ended without a complete paired event sequence'
    paired.extend((start, coverage, True) for start in open_notes.values())
    notes = []
    filtered = clipped = synthetic = dropped = 0
    for start, raw_end, estimated in paired:
        onset = float(start.start_time)
        if onset >= duration:
            filtered += 1
            continue
        if onset < 0 or onset >= coverage:
            dropped += 1
            continue
        drum = start.instrument == 'drums'
        offset = onset+.05 if drum else float(raw_end)
        estimated = estimated or drum
        synthetic += int(estimated)
        if offset > coverage:
            clipped += 1
            estimated = True
            offset = coverage
        if offset <= onset:
            dropped += 1
            continue
        notes.append(dict(note_id=f'note-{start.index}', pitch=start.pitch,
            start_seconds=onset, end_seconds=offset, instrument=start.instrument,
            program=0 if drum else program_for_instrument(start.instrument),
            is_drum=drum, end_estimated=bool(estimated)))
    notes.sort(key=lambda note: (note['start_seconds'], note['pitch'], note['note_id']))
    warnings = [ESTIMATE_WARNING]
    if filtered:
        warnings.append(f'Filtered {filtered} note starts in the padded audio tail.')
    if clipped:
        warnings.append(f'Clipped {clipped} note ends at the coverage boundary; end_estimated=True.')
    if synthetic:
        warnings.append(f'{synthetic} note ends use synthetic fallback/percussion durations; end_estimated=True.')
    if dropped:
        warnings.append(f'Dropped {dropped} notes outside completed coverage or without positive duration.')
    if not complete:
        warnings.append(f'Partial generation: {error}; only {coverage:g}s of completed-window coverage retained.')
    return dict(notes=notes, completion_status='complete' if complete else 'partial',
        coverage_seconds=coverage, completed_windows=completed, total_windows=total,
        filtered_padded_starts=filtered, clipped_ends=clipped, synthetic_ends=synthetic,
        warnings=warnings, error=error)


class MuScriptorRuntime:
    def __init__(self, config):
        from .checks import validate_config
        validate_config(config)
        self.config = dict(config)
        self.model = None

    def preload(self):
        if self.model is None:
            from .checks import asset_checks
            if not all(check['ok'] for check in asset_checks(self.config)):
                raise ValueError('Missing or empty local MuScriptor checkpoint')
            # Official synchronization uses the current CUDA device, even when
            # model tensors were placed on another explicit cuda:N device.
            if self.config['device'].startswith('cuda:'):
                import torch
                torch.cuda.set_device(self.config['device'])
            from muscriptor import TranscriptionModel
            # Preserve official CUDA FP16 autocast and FP32 conditioning/weights.
            self.model = TranscriptionModel.load_model(self.config['checkpoint'],
                device=self.config['device'], dtype='float32')

    def transcribe(self, request):
        import numpy as np
        import soundfile as sf
        source = request['source_path']
        info = sf.info(source)
        instruments = validate_request(info.frames/info.samplerate, request.get('instruments'))
        audio, rate = sf.read(source, always_2d=True, dtype='float32')
        if not audio.size or not np.isfinite(audio).all():
            raise ValueError('Source audio must be nonempty and finite')
        import torch
        mono = audio.mean(axis=1)
        waveform = torch.from_numpy(mono).unsqueeze(0)
        if rate != 16000:
            from muscriptor.utils.audio import resample
            waveform = resample(waveform, rate, 16000)
        resampled_frames = waveform.shape[-1]
        if resampled_frames < 1:
            raise ValueError('Source audio is shorter than one 16kHz sample')
        self.preload()
        events = self.model.transcribe((waveform, 16000), instruments=instruments,
            batch_size=1, cfg_coef=1.0, use_sampling=False, no_eos_is_ok=False, prelude_forcing=True)
        result = collect_events(events, info.frames/info.samplerate, self.model._program_for_instrument,
            total_windows=math.ceil(resampled_frames/(16000*WINDOW_SECONDS)))
        if info.channels > 1:
            result['warnings'].append('Channel-mean mono downmix may cause phase cancellation.')
        from .checks import weight_provenance
        result.update(time_origin='excerpt_seconds', model={
            'name': 'muscriptor-large', 'source_commit': SOURCE_REVISION,
            **weight_provenance(self.config, {})}, parameters=dict(
            sample_rate=16000, source_sample_rate=rate, input_channels=info.channels,
            source_duration_seconds=info.frames/info.samplerate, resampled_frames=resampled_frames,
            resampled_duration_seconds=resampled_frames/16000, resample='official_julius_sinc',
            downmix='channel_mean', window_seconds=WINDOW_SECONDS, batch_size=1,
            cfg_coef=1.0, use_sampling=False, no_eos_is_ok=False, prelude_forcing=True,
            instruments=instruments, weights_dtype='float32',
            compute_dtype='float16_autocast' if self.config['device'].startswith('cuda') else 'float32',
            prompt_enhancement=False))
        directory = Path(request['output_dir'])
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory/f'transcription-{uuid.uuid4().hex}.json'
        with destination.open('x') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        result['trace_path'] = str(destination.resolve())
        return result
