"""Stable Audio official inference adapter, loaded once by the model worker."""
from __future__ import annotations

import json
import os
from pathlib import Path

from speech_agent.models.errors import InvalidModelRequest
from speech_agent.models.output import save_wave
from speech_agent.models.stable_audio.contracts import validate_operation
from speech_agent.models.stable_audio.pe import StablePromptEnhancer


class StableAudioRuntime:
    def __init__(self, config):
        self.config = config
        self._steps()
        if config.get('dtype', 'fp16') not in {'fp16', 'fp32'}:
            raise ValueError('Stable Audio official runtime supports fp16 or fp32')
        for name in ('config', 'checkpoint', 't5_path', 'pe_config'):
            if not Path(config[name]).exists():
                raise ValueError(f'Stable Audio {name} path does not exist')
        # Each model runs in its own worker process. Disallow implicit hub downloads.
        if config.get('offline', True):
            os.environ['HF_HUB_OFFLINE'] = '1'
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
        self.model_config = json.loads(Path(config['config']).read_text(encoding='utf-8'))
        conditioners = self.model_config['model']['conditioning']['configs']
        text_configs = [item for item in conditioners if item['type'] == 't5gemma']
        if len(text_configs) != 1:
            raise ValueError('Stable Audio configuration must contain one T5Gemma conditioner')
        text_config = text_configs[0]['config']
        text_config['model_path'] = str(Path(config['t5_path']).resolve())
        text_config.pop('repo_id', None)
        text_config.pop('subfolder', None)
        if (self.model_config['sample_rate'] != 44100 or self.model_config['audio_channels'] != 2
                or self.model_config['sample_size'] < 380 * 44100):
            raise ValueError('Stable Audio Medium requires stereo 44.1 kHz and 380-second capacity')
        # Validate PE rules at startup, before allocating the GPU model.
        self.pe_rules = StablePromptEnhancer(config['pe_config'], {}).rules
        from stable_audio_3 import StableAudioModel
        from stable_audio_3.loading_utils import load_diffusion_cond

        half = config.get('dtype', 'fp16') == 'fp16'
        model = load_diffusion_cond(self.model_config, config['checkpoint'],
                                    device=config['device'], model_half=half)
        model.use_lora = False
        model.lora_names = []
        # Upstream stores this frozen encoder outside nn.Module registration and
        # otherwise migrates it on the first request. Do that exact initialization now.
        text = model.conditioner.conditioners[text_configs[0]['id']]
        text.model.to(config['device'])
        text.proj_out.to(config['device'])
        text.model.eval()
        text._device_initialized = True
        self.text_conditioner = text
        self.model = StableAudioModel(model, self.model_config, config['device'], half)

    def _steps(self):
        steps = self.config.get('steps', 8)
        if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
            raise ValueError('Stable Audio steps must be a positive integer')
        return steps

    def generate(self, request):
        from speech_agent.installation.provenance import model_provenance
        provenance = model_provenance('stable_audio', self.config)
        import soundfile as sf

        instruction = request.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip():
            raise InvalidModelRequest('Stable Audio instruction must be nonempty')
        source = request.get('source_path')
        source_duration = sf.info(source).duration if source is not None else None
        operation = request.get('operation')
        duration = validate_operation(operation, source_duration, request.get('target_duration'),
                                      request.get('strength'), request.get('regions'))
        seed = request.get('seed', 0)
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise InvalidModelRequest('Stable Audio seed must be a nonnegative integer')
        steps = self._steps()
        prepared = StablePromptEnhancer(self.pe_rules, request['deepseek']).enhance(
            {**request, 'target_duration': duration})
        # The official conditioner silently truncates. Reject instead of discarding
        # an explicit user constraint at the tail of a long enhanced description.
        tokens = self.text_conditioner.tokenizer([prepared['prompt']], truncation=False, padding=False)
        if len(tokens['input_ids'][0]) > self.text_conditioner.max_length:
            raise InvalidModelRequest(f'Stable Audio PE prompt exceeds {self.text_conditioner.max_length} text tokens; shorten the description')
        kwargs = {'prompt': prepared['prompt'], 'duration': duration,
                  'steps': steps, 'seed': seed,
                  'sample_size': self.model_config['sample_size'], 'batch_size': 1}
        if source is not None:
            import torchaudio
            waveform, sample_rate = torchaudio.load(source)
            audio = (sample_rate, waveform)  # Upstream API order differs from torchaudio.load.
            if operation == 'audio_to_audio':
                kwargs.update(init_audio=audio, init_noise_level=request['strength'])
            else:
                kwargs['inpaint_audio'] = audio
                if operation == 'continuation':
                    kwargs['inpaint_mask_start_seconds'] = source_duration
                    kwargs['inpaint_mask_end_seconds'] = duration
                else:
                    kwargs['inpaint_mask_start_seconds'] = [item['start'] for item in request['regions']]
                    kwargs['inpaint_mask_end_seconds'] = [item['end'] for item in request['regions']]
        # Official generate owns resampling, channel conversion, padding, SAME,
        # sampling, chunked decoding, clamp and final duration crop.
        audio = self.model.generate(**kwargs)
        if audio.ndim != 3 or audio.shape[0] != 1 or audio.shape[1] != 2:
            raise ValueError('Stable Audio must return one stereo waveform')
        path = save_wave(audio[0], self.model_config['sample_rate'], request['output_dir'], 'stable-audio')
        metadata = {'engine': 'Stable Audio 3', 'checkpoint': self.config['checkpoint'],
                    'model': self.config.get('model', 'medium'), 'revision': provenance.get('revision'), 'source_commit': provenance.get('source_commit'),
                    'operation': operation, 'seed': seed,
                    'sample_rate': self.model_config['sample_rate'], 'channels': 2,
                    'target_duration': duration, 'steps': kwargs['steps'],
                    'instruction': instruction, 'prompt': prepared['prompt'], 'pe': prepared['metadata']}
        for key in ('strength', 'regions', 'source_description'):
            if request.get(key) is not None:
                metadata[key] = request[key]
        return {'audio_path': path, 'metadata': metadata}
