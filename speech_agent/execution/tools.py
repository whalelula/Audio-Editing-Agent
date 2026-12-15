"""Capability-limited service for audio tools and explicit task control."""
from __future__ import annotations
import re

import copy
import math
import time
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from speech_agent.audio import Project
from speech_agent.audio.storage import new_id
from speech_agent.execution import TurnContext
from speech_agent.models.errors import redact_secrets


# Contracts stay in Python; all model-facing language is external configuration.
from functools import cached_property
from speech_agent.execution.registry import TOOL_CONTRACTS as TOOLS, CONTRACTS as CATALOG, TOOLS as REGISTRY
from speech_agent.execution.catalogue import described_tools



def _normalize_sam_spans(raw_spans) -> list[dict[str, float]]:
    """Normalize SAM span predictor anchors into clean start/end seconds."""
    if not isinstance(raw_spans, list):
        return []
    spans: list[dict[str, float]] = []
    for item in raw_spans:
        if not isinstance(item, (list, tuple)):
            continue
        if len(item) == 3:
            sign, start, end = item
            if sign != '+':
                continue
        elif len(item) == 2:
            start, end = item
        else:
            continue
        try:
            s, e = float(start), float(end)
        except (TypeError, ValueError):
            continue
        if math.isfinite(s) and math.isfinite(e) and e > s >= 0.0:
            spans.append({'start_seconds': round(s, 3), 'end_seconds': round(e, 3)})
    return spans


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
        from speech_agent.perception.project_audio import ProjectAudio
        self.audio_sources = ProjectAudio(self)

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
        errors = []
        for client in (self.dsp_process, self.engines, self.perception):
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
            if run.get('stopped'):
                raise ValueError('Workflow is stopped; no further operations are allowed')
            self.context.consume_tool_call(self.config.get('limits',{}).get('max_tool_calls',60))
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

    def _run_python(self, code):
        from speech_agent.execution.project_python import run_project_python
        return run_project_python(self, code)

    def _engine_start(self,engine,sample_id=None):
        sample=self.project.sample(sample_id) if sample_id else None
        self.context.consume_engine_call(engine, sample_id, self.config.get('limits',{}).get('max_engine_calls',6))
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
        payload = {'target_id':target.sample_id,'residual_id':residual.sample_id,'scores':result.get('scores',{}),
                   'scored_sample_id':target.sample_id}
        if self.config.get('loop', {}).get('sam_expose_spans', False):
            payload['predicted_spans'] = _normalize_sam_spans((result.get('metadata') or {}).get('spans'))
        return payload

    def _record_model(self,tool,operation,output,parameters,metadata,*,sample_id=None,reference_sample_id=None):
        """Retain effective conditions once, without service/debug payloads in context."""
        parameters={k:v for k,v in parameters.items() if v is not None}
        pe=metadata.get('pe',{})
        parameters.update(pe.get('prepared_params',pe.get('conditions',{})))
        for key in ('target_duration','nfe','cfg_strength','steps','shift','guidance_scale',
                    'prompt','caption','lyrics','strength','regions','start','end',
                    'track_name','track_classes','flow_conditioning'):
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

    def _run_auk(self,instruction,*,operation,sample_id=None,reference_sample_id=None,target_duration=None,seed=0,transcript=None):
        """Shared PE, model call and asset recording for the two AuK tools."""
        if target_duration is not None and (not math.isfinite(target_duration) or target_duration<=0):
            raise ValueError('target_duration must be positive and finite')
        input_id=sample_id or reference_sample_id
        sample,directory=self._engine_start('auk',input_id)
        if sample is not None and transcript is None:
            transcript=self._source_transcript(input_id)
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

    def _source_transcript(self, sample_id):
        """Use the source sample's cached words when AuK is called without a correction."""
        from speech_agent.perception.config import qwen_identity

        cache = self.context.state['transcripts']
        if sample_id not in cache:
            region = self.audio_sources.region(sample_id=sample_id)
            words = self.perception.transcribe(region.path)
            selected = qwen_identity(self.config.get('qwen', {}))
            self.context.cache_transcript(sample_id, {
                'sample_id': sample_id, 'transcript': words, 'coverage_seconds': region.duration,
                'observed': region.observed, 'model': selected['model'], 'provider': selected['provider'],
            })
        return cache[sample_id]['transcript']

    def _moss_transcribe(self, sample_id=None, render_id=None):
        from speech_agent.models.moss_transcribe.runtime import MODEL_NAME, parse_segments

        path, duration, identity = self.audio_sources.resolve(sample_id, render_id)
        self.context.consume_engine_call('moss_transcribe', sample_id or render_id,
                                        self.config.get('limits', {}).get('max_engine_calls', 6))
        loop_cfg = self.config.get('loop', {})
        tolerant = bool(loop_cfg.get('moss_tolerant_parse', False))
        result = (
            self.engines.moss_transcribe(path, str(self.output_directory), tolerant=True)
            if tolerant else
            self.engines.moss_transcribe(path, str(self.output_directory))
        )
        if result['model'] != MODEL_NAME or result['audio_seconds'] != duration:
            raise ValueError('MOSS transcription must cover the supplied recording with MOSS-Transcribe-Diarize')
        if result['segments'] != parse_segments(result['raw_text'], duration, tolerant=tolerant):
            raise ValueError('MOSS transcript segments differ from its decoded response')
        record = dict(result, **identity, observation_id=new_id('observation'),
                      kind='speaker_transcript')
        if tolerant and not result.get('segments'):
            record['no_speech_detected'] = True
            record['note'] = (
                'MOSS detected no recognizable speech segments in this audio. '
                'Avoid calling moss_transcribe on pure sound effects or instrumental audio.'
            )
        if loop_cfg.get('transcript_boundary_guard', False):
            segs = result.get('segments') or []
            covered = sum(max(0.0, s['end_seconds'] - s['start_seconds']) for s in segs)
            has_multi_clause = any(bool(re.search(r'[,;.!?。，；！？]\s*\S', s.get('text', ''))) for s in segs)
            near_full_coarse = (len(segs) <= 2 and duration > 0 and (covered / duration) >= 0.85)
            if has_multi_clause or near_full_coarse:
                record['coarse_segmentation_warning'] = True
                record['boundary_note'] = (
                    'MOSS segments are coarse speaker turns, not lyric-line or word-level cut points. '
                    'Detected multi-clause or near-full-duration segments; do not use segment count as '
                    'lyric-line count or deliver an uncropped source without vocal separation / narrow-window listening.'
                )
            else:
                record['boundary_note'] = (
                    'MOSS segments are coarse speaker turns, not lyric-line or word-level cut points; '
                    'verify exact cut boundaries with listening or vocal separation before trimming.'
                )
        self.context.record_observation(record)
        return record

    def _workflow_finish(self, render_id=None, summary='Task completed'):
        return self.completion.finish(render_id, summary)

    def _workflow_stop(self, reason):
        return self.completion.stop(reason)

    def finalize_after_agent(self, error=None, *, stage='agent'):
        return self.completion.finalize(error, stage=stage)
