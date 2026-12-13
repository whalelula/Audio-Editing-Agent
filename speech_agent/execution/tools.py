"""Capability-limited service for audio tools and explicit task control."""
from __future__ import annotations

import copy
import math
import time
import tempfile
import threading
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from speech_agent.audio import Project
from speech_agent.audio.types import duration_covers_frames
from speech_agent.audio.storage import new_id
from speech_agent.execution import TurnContext
from speech_agent.models.errors import redact_secrets


# Contracts stay in Python; all model-facing language is external configuration.
from functools import cached_property
from speech_agent.execution.registry import TOOL_CONTRACTS as TOOLS, CONTRACTS as CATALOG, TOOLS as REGISTRY
from speech_agent.execution.catalogue import described_tools


class ToolExecutor:
    def __init__(self, project: Project, config: dict, engines=None, perception=None, *, context: TurnContext):
        from speech_agent.execution.operations import OperationLog
        self.operations = OperationLog(project.root, lock=project.lock)
        from speech_agent.audio.process import DSPProcess
        self.dsp_process = DSPProcess()
        self.context=context
        self.project=project
        self.config=config
        self.project.ffmpeg_path=config.get('dsp',{}).get('ffmpeg_path')
        if engines is None:
            from speech_agent.models import EngineManager
            engines=EngineManager(config)
        if perception is None:
            from speech_agent.perception.process import BoundedQwenPerception
            perception=BoundedQwenPerception(config.get('qwen',{}))
        self.engines=engines
        self.perception=perception
        self._clients_closed = threading.Event()
        self.beat_perception = None
        from speech_agent.perception.omni_lens import OmniLens
        self.omni=OmniLens(self)

    @cached_property
    def durations(self):
        from speech_agent.execution.duration import DurationPreparation
        return DurationPreparation(self.project, self.context)

    @property
    def completion(self):
        # Completion owns no mutable state separate from the current TurnContext.
        from speech_agent.execution.completion import TaskCompletion
        return TaskCompletion(self.project, self.context, safe_error=self.safe_error)

    def cancel(self):
        """Interrupt this turn's clients; never stop a shared model service."""
        return self._release_clients('cancel')

    def close(self):
        """Dispose local clients and perception worker, retaining remote models."""
        return self._release_clients('close')

    def _release_clients(self, operation):
        self._clients_closed.set()
        errors = []
        for client in (self.dsp_process, self.engines, self.perception, self.beat_perception):
            if client is None:
                continue
            try:
                getattr(client, operation)()
            except Exception as exc:
                errors.append(self.safe_error(exc))
        return errors

    @cached_property
    def tool_catalog(self):
        return {tool['name']: tool for tool in described_tools(self.config)}

    def call(self, name: str, arguments: dict) -> dict:
        if name not in CATALOG:
            raise ValueError(f'Unknown tool: {name}')
        if name not in self.tool_catalog:
            raise ValueError(f'Tool is disabled by plugins or model_services.enabled: {name}')
        try:
            Draft202012Validator(CATALOG[name]['input_schema']).validate(arguments)
        except ValidationError as exc:
            raise ValueError(f'Invalid {name} arguments: {exc.message}') from None
        with self.project.lock:
            run=self.context.state
            if run.get('stopped') and name not in {'playing_inspect'}:
                raise ValueError('Workflow is stopped; no further operations are allowed')
            self.context.consume_tool_call(self.config.get('limits',{}).get('max_tool_calls'))
            started=time.monotonic()
            self.context.save('tool_started',{'name':name,'arguments':arguments})
            try:
                method=REGISTRY[name].handler
                result=getattr(self,method)(**copy.deepcopy(arguments))
                self.context.save('tool_finished',{'name':name,'seconds':time.monotonic()-started})
                return result
            except Exception as exc:
                self.context.save('tool_failed',{'name':name,'error':self.safe_error(exc),'seconds':time.monotonic()-started})
                raise

    def safe_error(self, exc) -> str:
        return redact_secrets(f'{type(exc).__name__}: {exc}',self.config)[-4000:]

    @property
    def output_directory(self):
        path = self.context.output_directory
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _playing_inspect(self):
        from speech_agent.audio.types import playback_duration
        state=self.project.snapshot()
        for clip in state['playlist']['clips'].values():
            source=state['assets'][clip['source_id']]
            clip['duration']=playback_duration(source['frames']/source['sample_rate'],
                                              clip['source_offset'], clip.get('source_end'),
                                              clip['playback_rate'])
        return state

    def _playing_add(self,sample_id,properties=None):
        properties=properties or {}
        if 'source_id' in properties:
            raise ValueError('Use sample_id when adding a clip')
        properties = self.durations.playback_properties(sample_id, properties)
        clip=self.project.add_clip(sample_id,**properties)
        return self.project._clip_record(clip)|{'duration':clip.duration}

    def _playing_update(self,clip_id,properties):
        current = self.project.state['playlist']['clips'][clip_id]
        sample_id = properties.get('source_id', current['source_id'])
        properties = self.durations.playback_properties(sample_id, properties)
        clip=self.project.update_clip(clip_id,**properties)
        return self.project._clip_record(clip)|{'duration':clip.duration}

    def _playing_remove(self,clip_id):
        self.project.remove_clip(clip_id)
        return {'removed_clip_id':clip_id}

    def _playing_replace(self,clip_id,source_ids):
        current = self.project.state['playlist']['clips'][clip_id]
        for sample_id in source_ids:
            self.durations.playback_properties(sample_id, current)
        clips=self.project.replace_clip(clip_id,source_ids)
        return {'clips':[self.project._clip_record(c)|{'duration':c.duration} for c in clips]}

    def _dsp_apply(self, sample_id, source_offset=0, source_end=None, gain=1,
                   playback_rate=1, pitch_semitones=0):
        import numpy as np
        import soundfile as sf
        from speech_agent.audio.dsp import process_sample, validate_output
        from speech_agent.audio.types import playback_duration

        record = self.project.state['assets'][sample_id]
        sr, channels = record['sample_rate'], record['channels']
        duration = playback_duration(record['frames'] / sr, source_offset, source_end, playback_rate)
        limits = self.project.state.get('render_limits', {})
        validate_output(sr, channels, round(duration * sr), limits)
        source = self.project.sample(sample_id)
        parameters = dict(source_offset=source_offset, source_end=source_end, gain=gain,
                          playback_rate=playback_rate, pitch_semitones=pitch_semitones)
        audio = process_sample(source, **parameters, limits=limits,
                               ffmpeg_path=self.project.ffmpeg_path, dsp_process=self.dsp_process)
        with tempfile.TemporaryDirectory(prefix='dsp_', dir=self.project.root / 'work') as directory:
            path = Path(directory) / 'processed.wav'
            sf.write(path, audio, sr, subtype='FLOAT')
            self.dsp_process.check_cancelled()
            output = self.project.import_asset(path)
        self.operations.record('dsp_apply', 'dsp', {'sample': output.sample_id},
                               input_sample_id=sample_id, parameters=parameters, turn_id=self.context.id)
        peak = float(np.max(np.abs(audio)))
        return dict(sample_id=output.sample_id, duration=output.duration, sample_rate=sr,
                    channels=channels, peak=peak, over_full_scale=peak > 1)

    def _engine_start(self,engine,sample_id=None):
        sample=self.project.sample(sample_id) if sample_id else None
        self.context.consume_engine_call(engine, sample_id, self.config.get('limits',{}).get('max_engine_calls'))
        directory=self.project.root/'work'/new_id(engine)
        directory.mkdir()
        return sample,directory

    def _sam_separation(self,sample_id,description,seed=0):
        sample,directory=self._engine_start('sam',sample_id)
        result=self.engines.separate(sample.file_path,description,str(directory),seed=seed)
        details_path=str(Path(result['trace_path']).relative_to(self.project.root))
        target=self.project.import_asset(result['target_path'])
        residual=self.project.import_asset(result['residual_path'])
        self.operations.record('sam-separation-tool','separate',
            {'target':target.sample_id,'residual':residual.sample_id}, input_sample_id=sample_id,
            parameters={'description':description,'seed':seed}, details_path=details_path, turn_id=self.context.id)
        return {'target_id':target.sample_id,'residual_id':residual.sample_id,'scores':result.get('scores',{}),
                'scored_sample_id':target.sample_id}

    def _record_model(self,tool,operation,output,parameters,metadata,*,sample_id=None,reference_sample_id=None):
        """Retain effective conditions once, without service/debug payloads in context."""
        parameters={k:v for k,v in parameters.items() if v is not None}
        pe=metadata.get('pe',{})
        parameters.update(pe.get('prepared_params',pe.get('conditions',{})))
        for key in ('target_duration','nfe','cfg_strength','steps','shift','guidance_scale',
                    'prompt','caption','lyrics','strength','regions','start','end',
                    'track_name','track_classes','flow_conditioning','style','cot','cfg_scale'):
            if metadata.get(key) is not None:
                parameters[key]=metadata[key]
        # AuK calls its prepared model prompt "instruction"; preserve the request separately.
        if metadata.get('instruction') and metadata['instruction']!=parameters.get('instruction'):
            parameters['prompt']=metadata['instruction']
        playback={k:metadata[k] for k in ('output_scope','source_offset_in_output') if k in metadata}
        self.operations.record(tool,operation,{'sample':output.sample_id},
            input_sample_id=sample_id, reference_sample_id=reference_sample_id,
            parameters=parameters, playback=playback or None,
            lm_metadata=metadata.get('lm_metadata'), turn_id=self.context.id)
        result={'sample_id':output.sample_id,'duration':output.duration,'operation':operation}
        if playback:
            result['metadata']=playback
        return result

    def _auk_edit(self,sample_id,instruction,target_duration=None,seed=0,transcript=None):
        return self._run_auk(instruction,operation='edit',sample_id=sample_id,
                             target_duration=target_duration,seed=seed,transcript=transcript)

    def _auk_generate(self,instruction,reference_sample_id=None,target_duration=None,seed=0,transcript=None):
        operation='zero_shot_tts' if reference_sample_id is not None else 'instruct_tts'
        return self._run_auk(instruction,operation=operation,reference_sample_id=reference_sample_id,
                             target_duration=target_duration,seed=seed,transcript=transcript)

    def _auk_source_transcript(self, input_id):
        for record in reversed(self.context.state.get('observations', [])):
            if record.get('kind') == 'speaker_transcript' and record.get('sample_id') == input_id:
                return ' '.join(seg['text'] for seg in record.get('segments', []))
        if any(t['name'] == 'moss_transcribe' for t in described_tools(self.config)):
            record = self._moss_transcribe(sample_id=input_id)
            return ' '.join(seg['text'] for seg in record.get('segments', []))
        return self.omni.transcribe(sample_id=input_id)['transcript']

    def _run_auk(self,instruction,*,operation,sample_id=None,reference_sample_id=None,target_duration=None,seed=0,transcript=None):
        """Shared PE, model call and asset recording for the two AuK tools."""
        if target_duration is not None and (not math.isfinite(target_duration) or target_duration<=0):
            raise ValueError('target_duration must be positive and finite')
        input_id=sample_id or reference_sample_id
        sample,directory=self._engine_start('auk',input_id)
        if sample is not None and transcript is None:
            transcript=self._auk_source_transcript(input_id)
        elif sample is not None and transcript == '':
            transcript='[NO_SPEECH]'
        result=self.engines.edit(sample.file_path if sample else None,instruction,str(directory),
                                 seed=seed,transcript=transcript,operation=operation,target_duration=target_duration)
        metadata=result.get('metadata',{})
        actual=metadata.get('operation',operation)
        output=self.project.import_asset(result['edited_path'])
        return self._record_model('AuK-edit-tool' if operation=='edit' else 'AuK-generate-tool',actual,output,
            {'instruction':instruction,'seed':seed,'target_duration':target_duration},metadata,
            sample_id=sample_id,reference_sample_id=reference_sample_id)

    def _stable_generate(self,instruction,target_duration,seed=0):
        return self._run_stable(None,instruction,'text_to_audio',target_duration,seed=seed)

    def _stable_edit(self,sample_id,instruction,mode,source_description=None,seed=0,
                     strength=None,regions=None,target_duration=None):
        if mode != 'continuation' and target_duration is not None:
            raise ValueError('target_duration is only supported for continuation editing')
        if source_description is not None and not source_description.strip():
            raise ValueError('source_description must not be empty')
        return self._run_stable(sample_id,instruction,mode,target_duration,seed=seed,
                                strength=strength,regions=regions,source_description=source_description)

    def _run_stable(self,sample_id,instruction,operation,target_duration,*,seed,
                    strength=None,regions=None,source_description=None):
        from speech_agent.models.stable_audio.contracts import validate_operation
        source=self.project.sample(sample_id) if sample_id is not None else None
        duration=validate_operation(operation,source.duration if source else None,target_duration,
                                    strength,regions)
        if not instruction.strip():
            raise ValueError('instruction must not be empty')
        _,directory=self._engine_start('stable_audio',sample_id)
        result=self.engines.stable_audio(source.file_path if source else None,instruction,str(directory),
            operation=operation,target_duration=duration,strength=strength,regions=regions,
            source_description=source_description,seed=seed)
        metadata=result['metadata']
        if metadata.get('operation') != operation:
            raise ValueError('Stable Audio returned a different operation')
        output=self.project.import_asset(result['audio_path'])
        return self._record_model('StableAudio-generate-tool' if sample_id is None else 'StableAudio-edit-tool',
            operation,output,{'instruction':instruction,'seed':seed,'target_duration':duration,
                'strength':strength,'regions':regions,'source_description':source_description},metadata,sample_id=sample_id)

    def _ace_generate(self,instruction,target_duration,**arguments):
        return self._run_ace(None,instruction,'text2music',target_duration=target_duration,**arguments)

    def _ace_edit(self,sample_id,instruction,mode,**arguments):
        return self._run_ace(sample_id,instruction,mode,**arguments)

    def _ace_separate(self,sample_id,instruction,track_name,seed=0):
        return self._run_ace(sample_id,instruction,'extract',track_name=track_name,seed=seed)

    def _run_ace(self,sample_id,instruction,operation,*,seed=0,reference_sample_id=None,**arguments):
        """Resolve model inputs and register one immutable output using the shared budget."""
        from speech_agent.models.ace_step.contracts import validate_operation
        source=self.project.sample(sample_id) if sample_id is not None else None
        if not instruction.strip():
            raise ValueError('instruction must not be empty')
        parameters=dict(arguments,instruction=instruction,seed=seed)
        if reference_sample_id is not None:
            arguments['reference_audio_path']=self.project.sample(reference_sample_id).file_path
        validate_operation(operation,source.duration if source else None,**arguments)
        _,directory=self._engine_start('ace_step',sample_id)
        result=self.engines.ace_step(source.file_path if source else None,instruction,str(directory),
                                    operation=operation,seed=seed,**arguments)
        metadata=result['metadata']
        if metadata.get('operation')!=operation:
            raise ValueError('ACE-Step returned a different operation')
        output=self.project.import_asset(result['audio_path'])
        tool=('ACEStep-generate-tool' if operation=='text2music' else
              'ACEStep-separate-tool' if operation=='extract' else 'ACEStep-edit-tool')
        return self._record_model(tool,operation,output,parameters,metadata,
                                  sample_id=sample_id,reference_sample_id=reference_sample_id)

    def _yue2_match_crop(self, sample_id, reference_sample_id=None, **options):
        from speech_agent.execution.yue2_match import match_crop
        return match_crop(self, sample_id, reference_sample_id, **options)

    def _yue2_generate(self, instruction, style=None, lyrics=None, instrumental=None,
                       cot=None, abc=None, cfg_scale=None,
                       semantic_temperature=None, seed=831001):
        from speech_agent.models.yue2.contracts import validate_pe_input
        from speech_agent.models.score_timing import abc_timing
        validate_pe_input(
            instruction, operation='generate', style=style, lyrics=lyrics,
            cot=cot, abc=abc, instrumental=instrumental,
            cfg_scale=cfg_scale, seed=seed, semantic_temperature=semantic_temperature)
        _, directory = self._engine_start('yue2')
        result = self.engines.yue2_generate(
            instruction, str(directory), operation='generate',
            style=style, lyrics=lyrics, cot=cot, abc=abc,
            instrumental=instrumental, cfg_scale=cfg_scale,
            semantic_temperature=semantic_temperature, seed=seed)
        output = self.project.import_asset(result['audio_path'])
        score = result.get('score_path')
        output_abc = Path(score).read_text(encoding='utf-8') if score and Path(score).is_file() else None
        effective_abc = output_abc if output_abc is not None else abc
        metadata = dict(result.get('metadata', {}))
        recorded = self._record_model(
            'YuE2-generate-tool', 'generate', output,
            {'instruction': instruction, 'style': style, 'lyrics': lyrics,
             'instrumental': instrumental, 'cot': cot, 'abc': abc,
             'cfg_scale': cfg_scale, 'semantic_temperature': semantic_temperature,
             'seed': seed},
            metadata)
        if effective_abc:
            recorded['abc'] = effective_abc
            recorded['score_timing'] = metadata.get('score_timing') or abc_timing(effective_abc)
        if metadata.get('pe'):
            recorded['style'] = metadata.get('style')
            recorded['cot'] = metadata.get('cot')
        return recorded

    def _yue2_edit(self, sample_id, instruction, style=None, lyrics=None,
                   instrumental=None, cot=None, abc=None, transcription_id=None,
                   source_description=None, cfg_scale=None,
                   semantic_temperature=None, seed=831001):
        from speech_agent.models.yue2.contracts import validate_pe_input
        from speech_agent.models.score_timing import generation_timing, transcription_timing
        source = self.project.sample(sample_id)
        abc_supplied = abc is not None
        validate_pe_input(
            instruction, operation='edit', style=style, lyrics=lyrics,
            cot=cot, abc=abc, instrumental=instrumental,
            source_description=source_description,
            cfg_scale=cfg_scale, seed=seed, semantic_temperature=semantic_temperature)
        records = [row for row in self.context.available_observations()
                   if row.get('kind') == 'lead_sheet_transcription']
        transcription = None
        auto_transcribed_abc = False
        if transcription_id is not None:
            transcription = next((row for row in records if row['observation_id'] == transcription_id), None)
            if transcription is None:
                raise ValueError('Unknown SheetSage2 transcription_id')
            if transcription.get('sample_id') != sample_id:
                raise ValueError('transcription_id must belong to the supplied sample_id')
            if abc is None:
                abc = transcription.get('abc')
                if not abc:
                    raise ValueError('SheetSage2 observation contains no ABC score')
                auto_transcribed_abc = True
        elif abc is not None:
            matches = [row for row in records
                       if row.get('sample_id') == sample_id and row.get('abc', '').strip() == abc.strip()]
            if len(matches) > 1:
                raise ValueError('Ambiguous SheetSage2 ABC; supply transcription_id')
            transcription = matches[0] if matches else None
        else:
            from speech_agent.models.registry import enabled_engines
            if 'sheetsage2' not in enabled_engines(self.config):
                raise ValueError('YuE2-edit-tool without abc/transcription_id requires sheetsage2 enabled in model_services')
            transcription = self._sheetsage2_transcribe(
                sample_id=sample_id, melody_only=(cot == 'melody'))
            abc = transcription['abc']
            auto_transcribed_abc = True

        if transcription is not None and not transcription.get('timing'):
            transcription['timing'] = transcription_timing(
                transcription['abc'],
                {'duration_seconds': transcription.get('coverage_seconds')},
                source_duration=source.duration)

        transcription_lyrics = self.omni.transcribe(sample_id=sample_id)['transcript']

        _, directory = self._engine_start('yue2', sample_id)
        result = self.engines.yue2_generate(
            instruction, str(directory), operation='edit',
            style=style, lyrics=lyrics, cot=cot, abc=abc,
            instrumental=instrumental, source_description=source_description,
            cfg_scale=cfg_scale, semantic_temperature=semantic_temperature,
            auto_transcribed_abc=auto_transcribed_abc, seed=seed)
        output = self.project.import_asset(result['audio_path'])
        score = result.get('score_path')
        output_abc = Path(score).read_text(encoding='utf-8') if score and Path(score).is_file() else None
        metadata = dict(result.get('metadata', {}))
        effective_input_abc = metadata.get('input_abc') or abc
        effective_abc = output_abc if output_abc is not None else effective_input_abc
        metadata['duration_context'] = generation_timing(
            effective_input_abc, output.duration, transcription, output_abc=output_abc)
        recorded = self._record_model(
            'YuE2-edit-tool', 'edit', output,
            {'instruction': instruction, 'style': style, 'lyrics': lyrics,
             'instrumental': instrumental, 'cot': cot, 'abc': effective_input_abc,
             'transcription_id': transcription['observation_id'] if transcription else None,
             'source_description': source_description,
             'cfg_scale': cfg_scale, 'semantic_temperature': semantic_temperature,
             'seed': seed},
            metadata, sample_id=sample_id)
        if effective_abc:
            recorded['abc'] = effective_abc
        recorded['input_abc'] = effective_input_abc
        recorded['transcription_abc'] = transcription['abc'] if transcription else None
        recorded['transcription_lyrics'] = transcription_lyrics
        recorded['duration_context'] = metadata['duration_context']
        evidence = dict(observation_id=new_id('observation'), kind='music_generation_timing',
                        sample_id=output.sample_id, duration_context=recorded['duration_context'])
        self.context.record_observation(evidence)
        recorded['observation_id'] = evidence['observation_id']
        recorded['generated_sample_id'] = output.sample_id
        recorded['duration_preparation'] = None
        self.context.save('yue2_matching_started', {'sample_id': output.sample_id})
        try:
            matching = self._yue2_match_crop(output.sample_id)
        except Exception as exc:
            self.dsp_process.check_cancelled()
            matching = dict(status='error', input_sample_id=output.sample_id,
                            reference_sample_id=sample_id,
                            reason=self.safe_error(exc), crop_applied=False)
        matching.setdefault('attempted', True)
        recorded['matching'] = matching
        if matching.get('crop_applied'):
            recorded['sample_id'] = matching['sample_id']
            recorded['duration'] = matching['duration']
            recorded['duration_preparation'] = matching['duration_preparation']
        self.context.record_observation(dict(
            observation_id=new_id('observation'),
            kind='yue2_matching', sample_id=recorded['sample_id'],
            generated_sample_id=output.sample_id, matching=copy.deepcopy(matching)))
        self.context.save('yue2_matching_finished', matching)
        return recorded

    def _sheetsage2_transcribe(self, sample_id=None, render_id=None,
                               start_seconds=None, end_seconds=None,
                               melody_only=False, preset='default', max_seconds=None):
        region = self.omni._region(sample_id=sample_id, render_id=render_id,
                                   start_seconds=start_seconds, end_seconds=end_seconds)
        identity_id = next(iter(region.identity.values()))
        _, directory = self._engine_start('sheetsage2', identity_id)
        with region.materialize() as path:
            result = self.engines.sheetsage2_transcribe(
                path, str(directory), melody_only=melody_only,
                preset=preset, max_seconds=max_seconds)
        metadata = result.get('metadata', {})
        timing = metadata.get('timing')
        if timing is None:
            from speech_agent.models.score_timing import transcription_timing
            timing = transcription_timing(
                result['abc'], metadata,
                source_duration=region.duration, artifact_dir=metadata.get('artifact_dir'))
        record = {
            'observation_id': new_id('observation'),
            'kind': 'lead_sheet_transcription',
            **region.identity,
            'observed': region.observed,
            'abc': result['abc'],
            'melody_only': melody_only,
            'preset': preset,
            'parameters': {'melody_only': melody_only, 'preset': preset, 'max_seconds': max_seconds},
            'completion_status': ('complete' if duration_covers_frames(
                metadata.get('duration_seconds'),
                region.end - region.start,
                region.sample_rate) else 'partial'),
            'coverage_seconds': metadata.get('duration_seconds'),
            'warnings': metadata.get('warnings', []),
            'timing': timing,
            'model': {
                key: metadata[key] for key in
                ('engine', 'source_commit', 'model_revision', 'base_revision')
                if metadata.get(key) is not None
            },
        }
        self.context.record_observation(record)
        return copy.deepcopy(record)

    def _omni_listen(self,**arguments):
        return self.omni.listen(**arguments)

    def _omni_transcribe(self,**arguments):
        return self.omni.transcribe(**arguments)

    def _omni_review(self,**arguments):
        return self.omni.review(**arguments)

    def _omni_measure(self, **arguments):
        return self.omni.measure(**arguments)

    def _omni_beats(self, sample_id=None, render_id=None):
        path, duration, identity = self.omni.resolve(sample_id, render_id)
        if self.beat_perception is None:
            from speech_agent.perception.beats import BoundedBeatPerception
            self.beat_perception = BoundedBeatPerception(self.config.get('beats', {}))
        # Cancellation may have happened while resolve or lazy construction was
        # running, before the client was visible to _release_clients.
        if self._clients_closed.is_set():
            self.beat_perception.cancel()
            from speech_agent.perception.qwen import PerceptionError
            raise PerceptionError('BeatThis operation was cancelled')
        result = self.beat_perception.analyze(path)
        record = result | identity | {'observation_id': new_id('observation'),
                                      'coverage_seconds': duration,
                                      'time_coordinates': 'source_seconds'}
        self.context.record_observation(record)
        return copy.deepcopy(record)

    @cached_property
    def music(self):
        from speech_agent.perception.music_lens import MusicLens
        return MusicLens(self)

    def _omni_music_transcribe(self, **arguments):
        return self.music.transcribe(**arguments)

    def _omni_music_analyze(self, **arguments):
        return self.music.analyze(**arguments)

    def _dsp_midi_summary(self, midi_id):
        from speech_agent.audio.midi import midi_summary
        return midi_summary(self.project.midi(midi_id))

    def _dsp_midi_query(self, midi_id, **arguments):
        from speech_agent.audio.midi import midi_query
        return midi_query(self.project.midi(midi_id), **arguments)

    def _dsp_midi_compare(self, candidate_midi_id, reference_midi_id, **arguments):
        from speech_agent.audio.midi import midi_compare
        record = midi_compare(self.project.midi(candidate_midi_id), self.project.midi(reference_midi_id), **arguments)
        record.update(observation_id=new_id('observation'), kind='midi_comparison',
                      candidate_midi_id=candidate_midi_id, reference_midi_id=reference_midi_id)
        self.context.record_observation(record)
        return record

    def _dsp_transients(self, **arguments):
        return self.music.features('transients', **arguments)

    def _dsp_envelope(self, **arguments):
        return self.music.features('envelope', **arguments)

    def _mixing_render(self):
        self.durations.validate_playlist(self.project.state['playlist'])
        for previous in reversed(self.context.state['renders']):
            if previous['playlist']==self.project.state['playlist']:
                return previous
        record = self.project.export(dsp_process=self.dsp_process)
        self.context.record_render(record)
        return record

    def _run_python(self, code):
        from speech_agent.execution.project_python import run_project_python
        return run_project_python(self, code)

    def _moss_transcribe(self, sample_id=None, render_id=None):
        from speech_agent.models.moss_transcribe.runtime import MODEL_NAME, parse_segments

        path, duration, identity = self.omni.resolve(sample_id, render_id)
        self.context.consume_engine_call('moss_transcribe', sample_id or render_id,
                                         self.config.get('limits', {}).get('max_engine_calls', 6))
        directory = self.project.root / 'work' / new_id('moss_transcribe')
        directory.mkdir(parents=True, exist_ok=True)
        result = self.engines.moss_transcribe(path, str(directory))
        if result['model'] != MODEL_NAME or result['audio_seconds'] != duration:
            raise ValueError('MOSS transcription must cover the supplied recording with MOSS-Transcribe-Diarize')
        if result['segments'] != parse_segments(result['raw_text'], duration):
            raise ValueError('MOSS transcript segments differ from its decoded response')
        record = dict(result, **identity, observation_id=new_id('observation'),
                      kind='speaker_transcript')
        self.context.record_observation(record)
        return record

    def _workflow_finish(self, render_id=None, summary='Task completed'):
        return self.completion.finish(render_id, summary)

    def _workflow_stop(self, reason):
        return self.completion.stop(reason)

    def finalize_after_agent(self, error=None, *, stage='agent'):
        return self.completion.finalize(error, stage=stage)
