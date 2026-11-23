"""Official Transformers remote-code adapter for SheetSage2."""
from __future__ import annotations

import os
from pathlib import Path
import uuid
import soundfile as sf

from .contracts import validate_request


class SheetSage2Runtime:
    def __init__(self, config):
        from .checks import validate_config
        validate_config(config)
        self.config = dict(config)
        self.model = None

    def preload(self):
        if self.model is not None:
            return
        from .checks import asset_checks
        if not all(item['ok'] for item in asset_checks(self.config)):
            raise ValueError('Missing or empty local SheetSage2/MERT2 snapshots')
        ffmpeg = self.config.get('ffmpeg', 'ffmpeg')
        if ffmpeg != 'ffmpeg':
            path = Path(ffmpeg).resolve()
            if not path.is_file():
                raise ValueError(f'SheetSage2 ffmpeg does not exist: {path}')
            os.environ['PATH'] = str(path.parent) + os.pathsep + os.environ.get('PATH', '')
        device = self.config.get('device', 'cuda')
        if device.startswith('cuda:'):
            import torch
            torch.cuda.set_device(device)
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(
            self.config['checkpoint'],
            base_model_path=self.config['base_model_path'],
            trust_remote_code=True,
            local_files_only=self.config.get('offline', True),
        ).eval().to(device)

    def transcribe(self, request):
        source = Path(request['source_path']).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        parameters = validate_request(
            melody_only=request.get('melody_only', False),
            preset=request.get('preset', 'default'),
            max_seconds=request.get('max_seconds'))
        self.preload()
        output = Path(request['output_dir']).resolve()/f'sheetsage2-{uuid.uuid4().hex}'
        result = self.model.transcribe(
            str(source), output_dir=str(output),
            dtype=self.config.get('dtype', 'bf16'), **parameters)
        score = output/'score.abc'
        if result.get('abc_error') or not result.get('abc') or not score.is_file():
            raise ValueError('SheetSage2 did not produce a usable ABC score: '
                             + str(result.get('abc_error') or 'missing score'))
        midi = output/'transcription.mid'
        from speech_agent.installation.provenance import model_provenance
        provenance = model_provenance('sheetsage2', self.config)
        metadata = {
            'engine': 'SheetSage2', 'operation': 'transcribe',
            'source_commit': provenance.get('source_commit'), **provenance,
            'duration_seconds': result.get('duration_seconds'),
            'num_events': result.get('num_events'),
            'warnings': list(result.get('warnings', [])),
            'preset': parameters['preset'], 'melody_only': parameters['melody_only'],
            'max_seconds': parameters['max_seconds'],
            'artifact_dir': str(output),
        }
        from speech_agent.models.score_timing import transcription_timing
        metadata['timing'] = transcription_timing(
            result['abc'], result, source_duration=sf.info(source).duration,
            artifact_dir=output)
        return {
            'abc': result['abc'], 'score_path': str(score),
            'midi_path': str(midi) if midi.is_file() else None,
            'events_path': str(output/'events.json') if (output/'events.json').is_file() else None,
            'metadata': metadata,
        }
