"""Project-aware audio observation. Listening never changes assets or playback."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from speech_agent.audio.storage import new_id
from speech_agent.perception.config import qwen_identity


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

    def listen(self, question, sample_id=None, render_id=None):
        if not question.strip():
            raise ValueError('A nonempty listening question is required')
        path, _, identity = self.resolve(sample_id, render_id)
        result = self.perception.listen(path, question)
        record = result | identity | {'question': question, 'observation_id': new_id('observation')}
        self.service.context.record_observation(record)
        return copy.deepcopy(record)

    def transcribe(self, sample_id=None, render_id=None):
        path, duration, identity = self.resolve(sample_id, render_id)
        key = sample_id or render_id
        cache = self.service.context.state['transcripts']
        if key not in cache:
            transcript = self.perception.transcribe(path)
            selected = qwen_identity(self.service.config.get('qwen', {}))
            record = identity | {'transcript': transcript, 'coverage_seconds': duration,
                                 'model': selected['model'], 'provider': selected['provider']}
            self.service.context.cache_transcript(key, record)
        return copy.deepcopy(cache[key])

    def review(self, criteria, sample_id=None, render_id=None,
               reference_sample_id=None, reference_render_id=None):
        if not criteria.strip():
            raise ValueError('Review requires nonempty criteria')
        path, _, identity = self.resolve(sample_id, render_id)
        reference = None
        reference_id = {}
        if reference_sample_id is not None or reference_render_id is not None:
            reference, _, ref = self.resolve(reference_sample_id, reference_render_id)
            reference_id = {'reference_' + k: v for k, v in ref.items()}
        verdict = self.perception.review(path, criteria, reference_path=reference)
        if verdict.get('status') not in {'pass', 'fail', 'uncertain', 'judge_error'}:
            verdict = {'status': 'judge_error', 'evidence': ['Invalid judge response']}
        record = verdict | identity | reference_id | {
            'criteria': criteria, 'review_id': new_id('review'),
            'turn_id': self.service.context.state.get('turn_id'),
        }
        self.service.context.record_review(record)
        return copy.deepcopy(record)
