"""Project-bound model and CPU music evidence, scoped in source frames."""
from contextlib import ExitStack
import copy
import hashlib
import json
import math
from pathlib import Path

from speech_agent.audio.storage import new_id


class MusicLens:
    def __init__(self, service):
        self.service = service
        self.project = service.project
        self.omni = service.omni

    def _key(self, engine, regions, parameters):
        from speech_agent.models.registry import get_model
        options = {**get_model(engine).defaults, **self.service.config.get(engine, {})}
        # These client locations/deadlines do not alter inference. Checkpoints,
        # source revision, devices and every other effective option remain bound.
        for key in ('worker_log', 'timeout', 'startup_timeout', 'service_url', 'python', 'internal_port'):
            options.pop(key, None)
        from importlib import import_module
        contract = import_module(f'speech_agent.models.{engine}.contracts')
        revisions = {name: getattr(contract, name) for name in
                     ('SOURCE_REVISION', 'MOSS_REVISION', 'WEIGHT_REVISION') if hasattr(contract, name)}
        checkpoint = Path(options['checkpoint']) if options.get('checkpoint') else None
        files = []
        if checkpoint is not None and checkpoint.is_file():
            files = [checkpoint]
        elif checkpoint is not None and checkpoint.is_dir():
            files = sorted(path for path in checkpoint.iterdir() if path.is_file() and
                           path.suffix in {'.safetensors', '.json', '.jinja', '.py'})
        signatures = [dict(name=path.name, bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
                      for path in files]
        inputs = [dict(identity=r.identity, start_frame=r.start, end_frame=r.end,
                       source_frames=r.frames, sample_rate=r.sample_rate) for r in regions]
        payload = dict(engine=engine, model_config=options, inputs=inputs, parameters=parameters,
                       adapter_revision=1, pinned_revisions=revisions, checkpoint_signatures=signatures)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def _cached(self, key):
        for record in reversed(self.service.context.available_observations()):
            if record.get('cache_key') == key and record.get('completion_status') == 'complete':
                if record.get('midi_id'): self.project.midi(record['midi_id'])
                return copy.deepcopy(record)
        return None

    @staticmethod
    def _limit(region):
        if region.duration > 30:
            raise ValueError('Music model inputs must each contain <=30 seconds; select a shorter range')

    def _start(self, engine, region):
        if self.service._clients_closed.is_set():
            raise ValueError('Music operation was cancelled')
        identity = next(iter(region.identity.values()))
        self.service.context.consume_engine_call(engine, identity,
            self.service.config.get('limits', {}).get('max_engine_calls', 6))
        directory = self.project.root / 'work' / new_id(engine)
        directory.mkdir()
        return directory

    def _register(self, record):
        record = dict(record, observation_id=new_id('observation'))
        self.service.context.record_observation(record)
        return copy.deepcopy(record)

    def transcribe(self, sample_id=None, render_id=None, start_seconds=None, end_seconds=None, instruments=None):
        from speech_agent.models.muscriptor.contracts import validate_request
        region = self.omni._region(sample_id, render_id, start_seconds, end_seconds)
        self._limit(region)
        instruments = validate_request(region.duration, instruments)
        key = self._key('muscriptor', [region], {'instruments': instruments})
        cached = self._cached(key)
        if cached is not None: return cached
        registered = self.project.find_midi(key)
        if registered is not None:
            return self._register(dict(kind='music_transcription', midi_id=registered['midi_id'],
                summary=registered['summary'], observed=registered['observed'],
                coverage_seconds=registered['observed']['coverage_seconds'], completion_status='complete',
                model=registered['model'], parameters=registered['parameters'], warnings=registered['warnings'],
                cache_key=key, time_origin='source_seconds'))
        directory = self._start('muscriptor', region)
        with region.materialize() as path:
            result = self.service.engines.music_transcribe(path, str(directory), instruments=instruments)
        complete = result.get('completion_status') == 'complete'
        coverage = result.get('coverage_seconds', 0)
        if not isinstance(coverage, (int, float)) or not math.isfinite(coverage) or not 0 <= coverage <= region.duration:
            raise ValueError('Invalid music transcription coverage')
        if complete and not math.isclose(coverage, region.duration, abs_tol=1e-8):
            raise ValueError('Complete transcription must cover the selected region')
        record = {key: copy.deepcopy(value) for key, value in result.items()
                  if key not in {'notes', 'trace_path'}}
        record.update(kind='music_transcription', observed=region.observed | {'coverage_seconds': coverage},
                      cache_key=key, time_origin='source_seconds')
        if complete:
            origin = region.start / region.sample_rate
            notes = [dict(note, start_seconds=note['start_seconds']+origin,
                          end_seconds=note['end_seconds']+origin) for note in result['notes']]
            midi = self.project.add_midi(notes, observed=region.observed, model=result.get('model', {}),
                                         parameters=result.get('parameters', {}), warnings=result.get('warnings'),
                                         cache_key=key)
            record.update(midi_id=midi['midi_id'], summary=midi['summary'])
        else:
            record['partial_note_count'] = len(result.get('notes', []))
        return self._register(record)

    def analyze(self, question, sample_id=None, render_id=None, start_seconds=None, end_seconds=None,
                reference_sample_id=None, reference_render_id=None,
                reference_start_seconds=None, reference_end_seconds=None):
        from speech_agent.models.moss_music.contracts import validate_question
        question = validate_question(question)
        region = self.omni._region(sample_id, render_id, start_seconds, end_seconds)
        reference = self.omni._reference(reference_sample_id, reference_render_id,
                                         reference_start_seconds, reference_end_seconds)
        regions = [region] + ([reference] if reference else [])
        for selected in regions: self._limit(selected)
        key = self._key('moss_music', regions, {'question': question})
        cached = self._cached(key)
        if cached is not None: return cached
        directory = self._start('moss_music', region)
        with ExitStack() as stack:
            path = stack.enter_context(region.materialize())
            ref_path = stack.enter_context(reference.materialize()) if reference else None
            result = self.service.engines.music_analyze(path, question, str(directory), reference_path=ref_path)
        record = {key: copy.deepcopy(value) for key, value in result.items() if key not in {'inputs', 'trace_path'}}
        inputs = result.get('inputs', [])
        if len(inputs) != len(regions) or [item.get('label') for item in inputs] != ['A', 'B'][:len(regions)]:
            raise ValueError('Music analysis returned incorrect ordered input coverage')
        record['inputs'] = []
        for label, selected, item in zip(['A', 'B'], regions, inputs):
            coverage = item.get('coverage_seconds', 0)
            if not isinstance(coverage, (int, float)) or not math.isfinite(coverage) or not 0 <= coverage <= selected.duration:
                raise ValueError('Invalid music analysis input coverage')
            record['inputs'].append({key: copy.deepcopy(value) for key, value in item.items() if key != 'path'} |
                                    dict(label=label, observed=selected.observed | {'coverage_seconds': coverage},
                                         time_origin='source_seconds', source_offset_seconds=selected.start / selected.sample_rate,
                                         model_time_origin=item.get('time_origin', 'excerpt_seconds')))
        if record.get('completion_status') == 'complete' and not record.get('generation_complete'):
            record['completion_status'] = 'partial'
        record.update(kind='music_analysis', question=question, cache_key=key, observed=region.observed,
                      answer_time_coordinates='input_excerpt_seconds',
                      time_origin='source_seconds')
        if reference: record['reference_observed'] = reference.observed
        return self._register(record)

    def features(self, kind, sample_id=None, render_id=None, start_seconds=None, end_seconds=None, **parameters):
        import soundfile as sf
        from speech_agent.perception import features
        region = self.omni._region(sample_id, render_id, start_seconds, end_seconds)
        origin = region.start / region.sample_rate
        if parameters.get('candidate_times') is not None:
            values = parameters['candidate_times']
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
                raise ValueError('candidate_times must be finite source seconds')
            parameters['candidate_times'] = [v-origin for v in values]
        with region.materialize() as path:
            data, rate = sf.read(path, dtype='float32', always_2d=True)
            result = getattr(features, kind)(data, rate, **parameters)
        absolute_times = {'time_seconds', 'candidate_time_seconds', 'peak_time_seconds',
                          'peak_support_start_seconds', 'peak_support_end_seconds', 'decay_end_seconds'}
        def locate(value):
            if isinstance(value, list): return [locate(item) for item in value]
            if isinstance(value, dict):
                return {key: item+origin if key in absolute_times else locate(item) for key, item in value.items()}
            return value
        record = locate(result) | dict(kind=kind, observed=region.observed, time_origin='source_seconds')
        return self._register(record)
