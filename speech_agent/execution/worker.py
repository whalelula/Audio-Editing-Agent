"""Private audio project for one delegation, with candidate and SAM stem handoffs."""
from copy import deepcopy
from io import BytesIO
import os
from pathlib import Path

import soundfile as sf

from speech_agent.audio import Project
from speech_agent.audio.storage import new_id, write_json
from speech_agent.execution.context import TurnContext
from speech_agent.execution.catalogue import loop_tools
from speech_agent.execution.registry import TOOLS
from speech_agent.execution.tools import ToolExecutor
from speech_agent.perception.regions import wav_bytes


def transfer_samples(source, destination, sample_ids):
    """Share immutable bytes, keeping their IDs. Commit all references together."""
    with destination.lock:
        records = {sid: deepcopy(source.state['assets'][sid]) for sid in sample_ids}
        for sid in records:
            if sid in destination.state['assets']:
                raise ValueError('Sample already present in destination')
        created = []
        try:
            for record in records.values():
                path = Path(record['file_path'])
                target = destination.root / path
                os.link(source.root / path, target)
                created.append(target)
            state = destination.state | {'assets': destination.state['assets'] | records}
            write_json(destination.root / 'project.json', state)
        except Exception:
            for target in created:
                target.unlink()
            raise
        destination.state['assets'].update(records)


class WorkerCall:
    def __init__(self, parent, *, root_id, generation, agent_id, call_id, task,
                 input_ids, constraints, acceptance_criteria, require_listener=False, transcript_input_ids=()):
        available_tools = loop_tools(parent.config, 'worker')
        if set(transcript_input_ids) - set(input_ids):
            raise ValueError('transcript_input_ids must identify delegated input samples')
        if any(not item.strip() for item in acceptance_criteria):
            raise ValueError('Empty acceptance criterion')
        directory = parent.context.directory / 'workers' / new_id('call')
        with parent.project.lock:
            if set(input_ids) - parent.project.state['assets'].keys():
                raise ValueError('Unknown delegated input sample')
            project = Project.create(directory, render_limits=parent.project.state['render_limits'])
            project.state['attachment_sample_ids'] = {
                label: sid for label, sid in parent.project.attachment_sample_ids.items() if sid in input_ids
            }
            transfer_samples(parent.project, project, input_ids)
        context = TurnContext.create(directory, task)
        context.update(root_id=root_id, generation=generation, agent_id=agent_id, call_id=call_id,
                       attachment_sample_ids=project.attachment_sample_ids,
                       input_ids=input_ids, available_tools=available_tools, constraints=constraints,
                       acceptance_criteria=acceptance_criteria, require_listener=require_listener,
                       transcript_input_ids=list(transcript_input_ids))
        settings = deepcopy(parent.config)
        settings.setdefault('qwen', {})['worker_log'] = str(context.directory / 'qwen.log')
        self.parent = parent
        self.executor = ToolExecutor(project, settings, context=context)
        self.input_ids = set(input_ids)
        self.available_tools = set(available_tools).intersection(parent.tool_catalog)
        self.listener_enabled = 'ask_listener_experts' in available_tools
        self.transcript_input_ids = transcript_input_ids
        self.transcript_failures = {}
        loop_cfg = parent.config.get('loop', {})
        self.delivery_gate = loop_cfg.get('delivery_gate', True)
        self.require_moss_for_auk = loop_cfg.get('require_moss_for_auk', True)
        self.criteria = acceptance_criteria
        self.require_listener = require_listener
        self.has_execution_evidence = False
        self.listener_results = []
        self.latest_outputs = set()
        self.sam_pairs = []
        self.result = None

    def tool(self, name, arguments):
        if name not in self.available_tools:
            raise ValueError(f'Tool is unavailable in the worker: {name}')
        if self.require_moss_for_auk and name in {'AuK-edit-tool', 'AuK-generate-tool'}:
            source = arguments.get('sample_id') or arguments.get('reference_sample_id')
            if source:
                try:
                    evidence = self._moss_transcript(source)
                except ValueError:
                    if source not in self.transcript_failures:
                        raise
                    supplied = arguments.get('transcript')
                    has_listening = any(
                        r.get('phase') != 'pre' and r.get('review_status') != 'incomplete'
                        for r in self.listener_results
                    )
                    if isinstance(supplied, str) and supplied.strip() and has_listening:
                        self.executor.context.save('moss_transcript_fallback', dict(
                            tool=name, sample_id=source,
                            moss_error=self.transcript_failures[source],
                            transcript=supplied.strip(),
                        ))
                    else:
                        raise ValueError(
                            f'moss_transcribe failed for {source} ({self.transcript_failures[source]}). '
                            f'Obtain listening evidence via ask_listener_experts and pass an explicit '
                            f'non-empty transcript argument to proceed with {name}.'
                        )
                else:
                    if not evidence['segments']:
                        supplied = arguments.get('transcript')
                        has_listening = any(
                            r.get('phase') != 'pre' and r.get('review_status') != 'incomplete'
                            for r in self.listener_results
                        )
                        if isinstance(supplied, str) and supplied.strip() and has_listening:
                            self.executor.context.save('moss_transcript_fallback', dict(
                                tool=name, sample_id=source,
                                moss_error='moss_transcribe detected no speech segments',
                                transcript=supplied.strip(),
                            ))
                        else:
                            raise ValueError(
                                f'moss_transcribe detected no speech segments for {source}. '
                                f'Obtain listening evidence via ask_listener_experts and pass an explicit '
                                f'non-empty transcript argument to proceed with {name}.'
                            )
                    elif 'transcript' not in arguments:
                        arguments = arguments | {'transcript': ' '.join(segment['text'] for segment in evidence['segments'])}
        try:
            result = self.executor.call(name, arguments)
        except Exception as exc:
            if name == 'moss_transcribe' and isinstance(arguments.get('sample_id'), str):
                self.transcript_failures[arguments['sample_id']] = self.executor.safe_error(exc)
            raise
        self.has_execution_evidence = True
        if name == 'sam-separation-tool':
            self.sam_pairs.append(dict(source_id=arguments['sample_id'], description=arguments['description'],
                                       target_id=result['target_id'], residual_id=result['residual_id']))
        if TOOLS[name].domain in {'editing', 'generation', 'separation'}:
            outputs = [{'sample_id': result[key], 'label': key.removesuffix('_id')}
                       for key in ('target_id', 'residual_id', 'sample_id') if key in result]
            if outputs:
                result = result | {'worker_audio': outputs}
        if result.get('worker_audio'):
            self.latest_outputs = {item['sample_id'] for item in result['worker_audio']}
        return result

    def _moss_transcript(self, sample_id):
        for record in reversed(self.executor.context.state['observations']):
            if record['kind'] == 'speaker_transcript' and record.get('sample_id') == sample_id:
                return record
        if sample_id in self.transcript_failures:
            raise ValueError(f'moss_transcribe failed for {sample_id}: {self.transcript_failures[sample_id]}')
        if 'moss_transcribe' not in self.available_tools:
            raise ValueError(f'moss_transcribe is unavailable for required transcription of {sample_id}')
        raise ValueError(f'A successful moss_transcribe result for sample_id {sample_id} is required')

    def media(self, selections):
        """One provider audio item, with source and joined time coordinates for every selected excerpt."""
        import numpy as np
        from speech_agent.perception.config import resolve_qwen
        from speech_agent.perception.qwen import QwenPerception
        from speech_agent.perception.regions import AudioRegion

        cfg = resolve_qwen(self.executor.config.get('qwen', {}))
        regions = []
        for item in selections:
            sid = item['sample_id']
            path = self.executor.project.sample(sid).file_path
            regions.append(AudioRegion.create(path, {'sample_id': sid}, item['start_seconds'], item['end_seconds']))
        rate = max(r.sample_rate for r in regions)
        channels = max(sf.info(r.path).channels for r in regions)
        # Separate excerpts by up to one second of silence, within the total upload budget.
        byte_budget = min(cfg['max_inline_bytes'], 7_000_000)
        total_seconds = min(cfg['window_seconds'], cfg.get('max_request_audio_seconds', float('inf')))
        total_frames = min(int(total_seconds * rate), (byte_budget - 1024) // (channels * 4))
        gap_frames = min(rate, total_frames // (2 * len(regions)))
        gap = gap_frames * (len(regions)-1)
        # Share the available frames, reallocating unused shares from shorter recordings.
        remaining = total_frames - gap
        limits = [0] * len(regions)
        for n, i in enumerate(sorted(range(len(regions)), key=lambda i: regions[i].duration)):
            r = regions[i]
            required = ((r.end - r.start) * rate + r.sample_rate - 1) // r.sample_rate
            limits[i] = min(remaining // (len(regions) - n), required)
            remaining -= limits[i]
        chunks, manifest, cursor = [], [], 0
        for i, (r, frames) in enumerate(zip(regions, limits)):
            source_frames = min(r.end-r.start, frames * r.sample_rate // rate)
            if source_frames < 1:
                raise ValueError('Audio budget is too small for these excerpts; select fewer or shorter ranges')
            with sf.SoundFile(r.path) as source:
                source.seek(r.start)
                data = source.read(source_frames, dtype='float32', always_2d=True)
            data = QwenPerception._align(data, r.sample_rate, rate, channels)
            if i:
                chunks.append(np.zeros((gap_frames, channels), dtype=np.float32))
                cursor += gap_frames
            chunks.append(data)
            manifest.append(r.identity | {'source_start': r.start/r.sample_rate,
                'source_end': (r.start+source_frames)/r.sample_rate, 'source_duration': r.frames/r.sample_rate,
                'audio_start': cursor/rate, 'audio_end': (cursor+len(data))/rate})
            cursor += len(data)
        with BytesIO() as wav:
            sf.write(wav, np.concatenate(chunks), rate, format='WAV', subtype='FLOAT')
            data = wav.getvalue()
        self.has_execution_evidence = True
        self.executor.context.save('worker_audio_read', {'regions': manifest})
        return data, manifest

    def audio(self, sample_id):
        project = self.executor.project
        record = project.state['assets'][sample_id]
        path = project.root / record['file_path']
        data = wav_bytes(path)
        self.has_execution_evidence = True
        return data

    def review(self, *, sample_id, question, criteria, reference_sample_id=None, phase='standalone',
               action=None, start_seconds=None, end_seconds=None):
        from speech_agent.perception.expert_review import listener_round

        if not self.listener_enabled:
            raise ValueError('Tool is unavailable in the worker: ask_listener_experts')
        if phase == 'standalone':
            if action is not None:
                raise ValueError('Standalone listening does not take action arguments')
        elif phase in {'pre', 'post'}:
            tool = action.get('tool') if isinstance(action, dict) else None
            if tool == 'sam-separation-tool':
                raise ValueError('SAM uses its own judge and CLAP; request standalone listening for a sample')
            if tool not in self.available_tools or TOOLS[tool].domain not in {'editing', 'generation', 'separation'}:
                raise ValueError('Listener action review requires an available model editing, generation or separation tool')
        else:
            raise ValueError('Unknown listener phase')
        context = self.executor.context
        context.consume_tool_call(self.executor.config.get('limits', {}).get('max_tool_calls', 60))
        request = dict(sample_id=sample_id, reference_sample_id=reference_sample_id, question=question,
                       criteria=criteria, phase=phase, start_seconds=start_seconds, end_seconds=end_seconds)
        review_id = new_id('listener')
        context.save('review_requested', dict(review_id=review_id, action=action, **request))
        had_execution_evidence = self.has_execution_evidence
        try:
            result = listener_round(project=self.executor.project, config=self.executor.config,
                                    save=context.save, safe_error=self.executor.safe_error, action=action, delegation={
                                        'task': context.instruction, 'constraints': context.state['constraints'],
                                        'acceptance_criteria': self.criteria}, **request)
        except Exception as exc:
            self.has_execution_evidence = had_execution_evidence
            context.save('review_failed', dict(review_id=review_id, phase=phase, error=self.executor.safe_error(exc)))
            raise
        event = 'listener_completed' if result['review_status'] == 'complete' else 'listener_' + result['review_status']
        context.save(event, dict(review_id=review_id, action=action, request=request, **result))
        self.listener_results.append(dict(listener_round_id=review_id, **request) | result)
        if phase != 'pre':
            qwen = result['qwen']
            opinions = list(result['reviews'])
            if qwen is not None:
                feedback = (dict(judgment=qwen['acceptance'], evidence=qwen['evaluation'])
                            if criteria else dict(description=qwen['evaluation']))
                opinions.append(dict(expert='qwen', model=qwen['model'], auditory_source=qwen.get('auditory_source', 'moss'), **feedback))
            for opinion in opinions:
                if result['review_status'] == 'incomplete':
                    # The original partial generation remains in the listener result, without review credit.
                    continue
                record = opinion | request | {'listener_round_id': review_id}
                if criteria:
                    context.record_review(record)
                else:
                    context.record_observation(record | {'observation_id': new_id('observation'), 'kind': 'description'})
        self.has_execution_evidence = had_execution_evidence or (
            phase != 'pre' and result['review_status'] != 'incomplete'
            and (bool(result['reviews']) or result['qwen'] is not None)
        )
        return result

    def _delivery_reviews(self, artifact_ids, *, recovery):
        if not self.delivery_gate:
            reports = []
            for sid in artifact_ids or self.executor.context.state['input_ids']:
                rounds = [item for item in self.listener_results if item['phase'] != 'pre' and item['sample_id'] == sid]
                if rounds:
                    reports.append(rounds[-1])
            return reports
        required = set(self.criteria)
        needs_review = bool(required or self.require_listener)
        if required and not artifact_ids and not recovery:
            raise ValueError('Publish a reviewed candidate produced by this call')
        reports = []
        for sid in artifact_ids or self.executor.context.state['input_ids']:
            rounds = [item for item in self.listener_results if item['phase'] != 'pre' and item['sample_id'] == sid]
            matching = [item for item in rounds if required <= set(item['criteria'])]
            if matching:
                reports.append(matching[-1])
            elif artifact_ids and recovery:
                # Preserve the actual listening result, without endorsing different criteria.
                record = rounds[-1] if rounds else dict(sample_id=sid, criteria=[], reviews=[], qwen=None)
                reports.append(record | dict(review_status='incomplete', acceptance='unassessed',
                                             reason='No review of this candidate covers the delegated criteria'))
            elif artifact_ids and needs_review:
                raise ValueError('Missing Listener Expert review of the selected candidate and delegated criteria')
        if not artifact_ids and needs_review and not recovery and not any(
                report['review_status'] != 'incomplete' for report in reports):
            raise ValueError('Missing Listener Expert evidence for the delegated input')
        return reports

    def close(self, *, status, artifact_ids, conclusion):
        if not conclusion.strip():
            raise ValueError('A conclusion or failure reason is required')
        request = dict(status=status, artifact_ids=artifact_ids, conclusion=conclusion)
        produced_ids = self.executor.project.state['assets'].keys() - self.input_ids
        reports = []
        invalid_selection = set(artifact_ids) - produced_ids
        if invalid_selection:
            if status != 'incomplete':
                raise ValueError('Only samples produced by this call may be published')
            status, artifact_ids = 'failure', []
            conclusion += '. Selection rejected: only samples produced by this call may be published'
        elif status == 'incomplete' and not artifact_ids:
            reviewed_order = [
                r['sample_id'] for r in self.listener_results
                if r.get('phase') != 'pre' and r.get('sample_id') in produced_ids
            ]
            if reviewed_order:
                latest_reviewed = reviewed_order[-1]
                artifact_ids = [latest_reviewed]
                conclusion += f'. Recovered latest reviewed candidate {latest_reviewed} (incomplete)'
            else:
                status = 'failure'
                if produced_ids:
                    conclusion += '. No reviewed candidate produced before budget exhaustion'
                reports = [r for r in self.listener_results if r['sample_id'] in self.input_ids]
        transcripts = []
        if status == 'success':
            for sample_id in self.transcript_input_ids:
                try:
                    record = self._moss_transcript(sample_id)
                except ValueError:
                    if sample_id in self.transcript_failures and self.has_execution_evidence:
                        transcripts.append({
                            'sample_id': sample_id, 'model': None, 'segments': [],
                            'error': self.transcript_failures[sample_id],
                        })
                    else:
                        raise
                else:
                    transcripts.append({key: record[key] for key in ('sample_id', 'model', 'segments')})
            reports = self._delivery_reviews(artifact_ids, recovery=False)
            if not self.has_execution_evidence:
                raise ValueError('A successful worker needs actual audio input or a successful tool result')
            if self.delivery_gate and any(report['review_status'] == 'incomplete' for report in reports):
                status = 'incomplete'
        elif status == 'incomplete':
            reports = self._delivery_reviews(artifact_ids, recovery=True)
        elif status != 'failure' or artifact_ids:
            raise ValueError('A failed call cannot publish audio')
        errors = self.executor.close()
        if errors:
            raise RuntimeError('; '.join(errors))
        # Cancellation or invalid selection discards private work. Ordinary handoffs retain both SAM stems,
        # even when no final candidate qualified for delivery.
        pairs = self.sam_pairs if request['status'] != 'failure' and not invalid_selection else []
        publish_ids = list(artifact_ids)
        for pair in pairs:
            publish_ids.extend((pair['target_id'], pair['residual_id']))
        if publish_ids:
            transfer_samples(self.executor.project, self.parent.project, publish_ids)
        self.result = dict(status=status, artifact_ids=artifact_ids, conclusion=conclusion)
        if pairs:
            self.result['sam_pairs'] = pairs
        self.close_request = request
        if reports:
            self.result['listener_reviews'] = reports
        if transcripts:
            self.result['transcripts'] = transcripts
        self.executor.context.update(status=status, result=self.result)
        return self.result
