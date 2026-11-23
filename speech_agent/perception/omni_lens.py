"""Project-aware audio observation. Listening never changes assets or playback."""
from __future__ import annotations

import copy
from contextlib import ExitStack
import json
from pathlib import Path

from speech_agent.audio.storage import new_id
from speech_agent.perception.config import qwen_identity
from speech_agent.perception.regions import AudioRegion


class OmniLens:
    def __init__(self, service):
        self.service = service
        self.project = service.project

    @property
    def perception(self):
        return self.service.perception

    def resolve(self, sample_id=None, render_id=None):
        if (sample_id is None) == (render_id is None):
            raise ValueError('Supply exactly one sample_id or render_id')
        if sample_id is not None:
            sample = self.project.sample(sample_id)
            return sample.file_path, sample.duration, {'sample_id': sample_id}
        render = self._observed_render(render_id)
        import soundfile as sf
        info = sf.info(render['path'])
        return render['path'], info.duration, {'render_id': render_id}

    def _observed_render(self, render_id):
        for record in self.service.context.state['renders']:
            if record['render_id'] == render_id:
                return record
        # Persisted turn contexts register historical renders. Never accept a
        # caller-supplied path or make an old render eligible for final delivery.
        for snapshot in sorted((self.project.root / 'turns').glob('turn_*/context.json')):
            if not snapshot.resolve().is_relative_to(self.project.root.resolve()):
                continue
            state = json.loads(snapshot.read_text())
            for record in state.get('renders', []):
                if record['render_id'] == render_id:
                    path = Path(record['path']).resolve()
                    if not path.is_relative_to(self.project.root.resolve()):
                        raise ValueError('Historical render must belong to the current project')
                    return record
        raise ValueError('Unknown render_id')

    def _region(self, sample_id=None, render_id=None, start_seconds=None, end_seconds=None):
        path, _, identity = self.resolve(sample_id, render_id)
        return AudioRegion.create(path, identity, start_seconds, end_seconds)

    def _reference(self, sample_id, render_id, start, end):
        if sample_id is None and render_id is None:
            if start is not None or end is not None:
                raise ValueError('reference range requires a reference sample_id or render_id')
            return None
        return self._region(sample_id, render_id, start, end)

    @staticmethod
    def _located(result, region, reference=None):
        result = copy.deepcopy(result)
        windows = result.get('windows', [])
        intervals = [(window['start'], window['end']) for window in windows]

        def covered(duration):
            if not intervals:
                fallback = 0 if result.get('status') == 'judge_error' else duration
                return min(duration, max(0, result.get('coverage_seconds', fallback)))
            total, right = 0.0, 0.0
            for start, end in sorted(intervals):
                left, end = max(0, start), min(duration, end)
                total += max(0, end - max(left, right))
                right = max(right, end)
            return total

        coverage = covered(region.duration)
        reference_coverage = covered(reference.duration) if reference is not None else None
        for window in windows:
            start, end = window['start'], window['end']
            window['start'] = region.start / region.sample_rate + min(region.duration, max(0, start))
            window['end'] = region.start / region.sample_rate + min(region.duration, max(0, end))
            if reference is not None:
                window['reference_start'] = reference.start / reference.sample_rate + min(reference.duration, max(0, start))
                window['reference_end'] = reference.start / reference.sample_rate + min(reference.duration, max(0, end))
        result['coverage_seconds'] = coverage
        result['observed'] = region.observed | {'coverage_seconds': result['coverage_seconds']}
        if reference is not None:
            result['reference_observed'] = reference.observed | {
                'coverage_seconds': reference_coverage}
        # Qwen's multi-window answer includes local labels; rebuild those labels
        # from the remapped structured windows, without rewriting model prose.
        if len(windows) > 1 and all('text' in window for window in windows):
            result['answer'] = '\n'.join(f"[{w['start']:.3f}–{w['end']:.3f}s] {w['text']}" for w in windows)
        return result

    def listen(self, question, sample_id=None, render_id=None, start_seconds=None, end_seconds=None):
        if not question.strip():
            raise ValueError('A nonempty listening question is required')
        region = self._region(sample_id, render_id, start_seconds, end_seconds)
        prompt = question + (region.note() if not region.full else '')
        with region.materialize() as path:
            result = self.perception.listen(path, prompt)
        record = self._located(result, region) | region.identity | {'question': question, 'observation_id': new_id('observation')}
        self.service.context.record_observation(record)
        return copy.deepcopy(record)

    def transcribe(self, sample_id=None, render_id=None, start_seconds=None, end_seconds=None):
        region = self._region(sample_id, render_id, start_seconds, end_seconds)
        key = sample_id or render_id
        if not region.full:
            key = f'{key}:frames:{region.start}:{region.end}'
        cache = self.service.context.state['transcripts']
        if key not in cache:
            with region.materialize() as path:
                transcript = self.perception.transcribe(path)
            selected = qwen_identity(self.service.config.get('qwen', {}))
            record = region.identity | {'transcript': transcript, 'coverage_seconds': region.duration,
                                 'observed': region.observed,
                                 'model': selected['model'], 'provider': selected['provider']}
            self.service.context.cache_transcript(key, record)
        result = copy.deepcopy(cache[key])
        result.setdefault('observed', region.observed)
        return result

    def review(self, criteria, sample_id=None, render_id=None,
               reference_sample_id=None, reference_render_id=None, start_seconds=None, end_seconds=None,
               reference_start_seconds=None, reference_end_seconds=None):
        if not criteria.strip():
            raise ValueError('Review requires nonempty criteria')
        preparation = self.service.durations.for_sample(sample_id) if sample_id is not None else None
        if preparation and start_seconds is None and end_seconds is None:
            start_seconds, end_seconds = preparation['source_offset'], preparation['source_end']
        region = self._region(sample_id, render_id, start_seconds, end_seconds)
        reference = self._reference(reference_sample_id, reference_render_id,
                                    reference_start_seconds, reference_end_seconds)
        reference_id = {'reference_' + k: v for k, v in reference.identity.items()} if reference else {}
        ranged = not region.full or (reference is not None and not reference.full)
        prompt = criteria + (region.note() + (reference.note('reference') if reference else '') if ranged else '')
        with ExitStack() as stack:
            path = stack.enter_context(region.materialize())
            ref_path = stack.enter_context(reference.materialize()) if reference else None
            verdict = self.perception.review(path, prompt, reference_path=ref_path)
        if verdict.get('status') not in {'pass', 'fail', 'uncertain', 'judge_error'}:
            verdict = {'status': 'judge_error', 'evidence': ['Invalid judge response']}
        record = self._located(verdict, region, reference) | region.identity | reference_id | {
            'criteria': criteria, 'review_id': new_id('review'),
            'turn_id': self.service.context.state.get('turn_id'),
        }
        if preparation:
            record['duration_preparation'] = preparation
        self.service.context.record_review(record)
        return copy.deepcopy(record)

    def measure(self, sample_id=None, render_id=None, start_seconds=None, end_seconds=None,
                reference_sample_id=None, reference_render_id=None,
                reference_start_seconds=None, reference_end_seconds=None):
        """Offline waveform evidence; never event counting or a perceptual verdict."""
        from speech_agent.perception.qwen import QwenPerception

        region = self._region(sample_id, render_id, start_seconds, end_seconds)
        reference = self._reference(reference_sample_id, reference_render_id,
                                    reference_start_seconds, reference_end_seconds)
        with ExitStack() as stack:
            data, sr = QwenPerception._read(stack.enter_context(region.materialize()))
            own = QwenPerception._measure(data, data, sr)
            measurements = {'duration_seconds': region.duration, 'peak': own['candidate_peak'],
                            'rms': own['candidate_rms'], 'sample_rate': sr, 'channels': data.shape[1]}
            if reference is not None:
                ref, ref_sr = QwenPerception._read(stack.enter_context(reference.materialize()))
                ref_own = QwenPerception._measure(ref, ref, ref_sr)
                measurements.update(reference_duration_seconds=reference.duration,
                                    reference_peak=ref_own['candidate_peak'], reference_rms=ref_own['candidate_rms'],
                                    reference_sample_rate=ref_sr, reference_channels=ref.shape[1])
                fit_sr, channels = max(sr, ref_sr), max(data.shape[1], ref.shape[1])
                a = QwenPerception._align(ref, ref_sr, fit_sr, channels)
                b = QwenPerception._align(data, sr, fit_sr, channels)
                fit = QwenPerception._measure(a, b, fit_sr)
                measurements.update({key: fit[key] for key in (
                    'aligned_gain_estimate', 'gain_fit_residual_rms', 'gain_fit_max_absolute_error')})
                measurements['fit_alignment'] = 'selected region starts; resampled to common rate; mono expanded when needed'
        record = region.identity | {'observation_id': new_id('observation'), 'kind': 'measurement',
                                    'observed': region.observed, 'measurements': measurements,
                                    'semantics': 'Peak is maximum absolute sample amplitude; RMS averages all frames and channels. '
                                    'Values use linear waveform amplitude, not perceived loudness. Gain fit is least squares '
                                    'candidate = gain * reference, only for equal aligned shapes and nonzero reference energy; '
                                    'no time-shift search. Residuals measure deviations from that fit, not semantic preservation.'}
        if reference is not None:
            record.update({'reference_' + k: v for k, v in reference.identity.items()})
            record['reference_observed'] = reference.observed
        self.service.context.record_observation(record)
        return copy.deepcopy(record)
