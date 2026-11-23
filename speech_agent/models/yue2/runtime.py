"""Official YuE2 pipeline adapter with persistent model loading and DeepSeek PE."""
from __future__ import annotations

from pathlib import Path
import uuid

from .contracts import validate_request, validate_semantic_temperature
from .pe import YuEPromptEnhancer


class YuE2Runtime:
    def __init__(self, config):
        from .checks import validate_config
        validate_config(config)
        self.config = dict(config)
        self.pe_rules = (YuEPromptEnhancer(config['pe_config'], config.get('deepseek', {})).rules
                         if config.get('pe_config') else None)
        self.pipeline = None

    def preload(self):
        if self.pipeline is not None:
            return
        from .checks import asset_checks
        if not all(item['ok'] for item in asset_checks(self.config)):
            raise ValueError('Missing or empty local YuE2 checkpoint snapshots')
        device = self.config.get('device', 'cuda')
        if device.startswith('cuda:'):
            import torch
            torch.cuda.set_device(device)
        from yue2 import YuE2Pipeline
        self.pipeline = YuE2Pipeline.from_pretrained(
            self.config['model_path'],
            vae=self.config['vae_path'],
            device=device,
            memory_budget_gib=self.config.get('memory_budget_gib', 24),
            backend=self.config.get('backend', 'torch'),
            quantization=self.config.get('quantization', 'none'),
            offload_ar=self.config.get('offload_ar', False),
            local_files_only=self.config.get('offline', True),
            verify_hashes=self.config.get('verify_hashes', True),
            progress=False,
        )

    def generate(self, request):
        pe_metadata = None
        if 'instruction' in request and request.get('instruction') is not None:
            pe_config = self.config.get('pe_config')
            if not pe_config:
                raise ValueError('YuE2 PE requires yue2.pe_config')
            enhanced = YuEPromptEnhancer(pe_config, request.get('deepseek', {})).enhance(request)
            pe_metadata = enhanced['metadata']
            abc = enhanced['abc']
            if request.get('auto_transcribed_abc') and enhanced['cot'] == 'melody' and abc:
                from speech_agent.models.score_timing import strip_abc_chords
                abc = strip_abc_chords(abc)
            parameters = validate_request(
                enhanced['style'], enhanced['lyrics'],
                cot=enhanced['cot'], abc=abc,
                cfg_scale=enhanced['cfg_scale'], seed=enhanced['seed'])
        else:
            parameters = validate_request(
                request.get('style'), request.get('lyrics'),
                cot=request.get('cot', 'full'), abc=request.get('abc'),
                cfg_scale=request.get('cfg_scale'), seed=request.get('seed', 831001))
        temperature = validate_semantic_temperature(request.get('semantic_temperature'))
        self.preload()
        kwargs = {key: value for key, value in parameters.items() if value is not None}
        kwargs['semantic_sampling'] = {'temperature': temperature}
        result = self.pipeline(**kwargs)
        output = Path(request['output_dir']).resolve()
        artifacts = output/f'yue2-{uuid.uuid4().hex}'
        result.save_artifacts(artifacts)
        audio = artifacts/'audio.flac'
        if not audio.is_file() or audio.stat().st_size == 0:
            raise ValueError('YuE2 did not produce audio.flac')
        from speech_agent.installation.provenance import model_provenance
        provenance = model_provenance('yue2', self.config)
        metadata = {
            'engine': 'YuE2',
            'operation': request.get('operation', 'generate'),
            'source_commit': provenance.get('source_commit'),
            **provenance, 'sample_rate': int(result.sample_rate), 'channels': 2,
            'style': parameters['style'], 'lyrics': parameters['lyrics'],
            'cot': parameters['cot'], 'seed': parameters['seed'],
            'cfg_scale': parameters['cfg_scale'], 'score_supplied': parameters['abc'] is not None,
            'semantic_sampling': {'temperature': temperature},
            'truncated': dict(result.truncated), 'artifact_dir': str(artifacts),
            'timing': dict(result.timing),
        }
        if pe_metadata is not None:
            metadata['pe'] = pe_metadata
            metadata['instruction'] = pe_metadata['instruction']
        import soundfile as sf
        from speech_agent.models.score_timing import abc_timing
        metadata['output_duration_seconds'] = sf.info(audio).duration
        metadata['input_abc'] = parameters['abc']
        metadata['input_score_timing'] = abc_timing(parameters['abc']) if parameters['abc'] else None
        effective_score = artifacts/'score.abc'
        metadata['score_timing'] = abc_timing(effective_score.read_text(encoding='utf-8')) if effective_score.is_file() else None
        return {'audio_path': str(audio), 'score_path': str(artifacts/'score.abc')
                if (artifacts/'score.abc').is_file() else None,
                'artifact_dir': str(artifacts), 'metadata': metadata}
