"""Resolve registered sample and render identities in one audio project."""
import json
from pathlib import Path

from speech_agent.perception.regions import AudioRegion


class ProjectAudio:
    def __init__(self, service):
        self.service = service
        self.project = service.project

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

    def region(self, sample_id=None, render_id=None, start_seconds=None, end_seconds=None):
        path, _, identity = self.resolve(sample_id, render_id)
        return AudioRegion.create(path, identity, start_seconds, end_seconds)
