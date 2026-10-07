"""Persistent ACE-Step adapter retaining the official conditioning and decoding paths."""
from __future__ import annotations

import json
import os
from pathlib import Path

from speech_agent.models.ace_step.contracts import finite, validate_operation
from speech_agent.models.ace_step.pe import AcePromptEnhancer
from speech_agent.models.output import save_wave


def _require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'Missing or empty ACE-Step asset: {path}')


def validate_checkpoints(config):
    """Read-only local preflight; never download the unwanted default Turbo model."""
    root = Path(config['checkpoint_root'])
    model = config.get('model', 'acestep-v15-base')
    lm_model = config.get('lm_model', 'acestep-5Hz-lm-1.7B')
    if model != 'acestep-v15-base' or lm_model != 'acestep-5Hz-lm-1.7B':
        raise ValueError('ACE-Step integration requires base DiT and 1.7B LM')
    for name in (model, 'vae', 'Qwen3-Embedding-0.6B', lm_model):
        folder = root / name
        _require_file(folder / 'config.json')
        try:
            model_config = json.loads((folder / 'config.json').read_text())
        except (ValueError, UnicodeError):
            raise ValueError(f'Invalid ACE-Step model configuration: {folder}') from None
        if not isinstance(model_config, dict):
            raise ValueError(f'Invalid ACE-Step model configuration: {folder}')
        indexes = list(folder.glob('*.safetensors.index.json'))
        if indexes:
            for index in indexes:
                try:
                    shards = set(json.loads(index.read_text())['weight_map'].values())
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise ValueError(f'Invalid ACE-Step weight index: {index}') from None
                if not shards:
                    raise ValueError(f'Empty ACE-Step weight index: {index}')
                for shard in shards:
                    if not isinstance(shard, str) or Path(shard).name != shard:
                        raise ValueError(f'Invalid ACE-Step weight shard in {index}')
                    _require_file(folder / shard)
        else:
            weights = [folder / 'model.safetensors', folder / 'diffusion_pytorch_model.safetensors']
            if not any(path.is_file() and path.stat().st_size for path in weights):
                raise ValueError(f'Missing ACE-Step safetensors weights: {folder}')
        if name in ('Qwen3-Embedding-0.6B', lm_model):
            for filename in ('tokenizer.json', 'tokenizer_config.json'):
                _require_file(folder / filename)
    _require_file(root / model / 'silence_latent.pt')
    # Upstream synchronizes Python/config files in this folder. It must be private.
    base = root / model
    if base.is_symlink() or (base / 'config.json').is_symlink() or any(p.is_symlink() for p in base.glob('*.py')):
        raise ValueError('ACE-Step base model code/config must be private copies, not shared symlinks')


class AceRuntime:
    def __init__(self, config):
        self.config = config
        validate_checkpoints(config)
        self._settings()
        self.pe_rules = AcePromptEnhancer(config['pe_config'], config.get('deepseek', {})).rules
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['ACESTEP_CHECKPOINTS_DIR'] = str(Path(config['checkpoint_root']).resolve())
        import torch
        from acestep.gpu_config import get_global_gpu_config
        from acestep.handler import AceStepHandler
        from acestep.llm_inference import LLMHandler

        device = config.get('device', 'cuda')
        if not str(device).startswith('cuda') or not torch.cuda.is_available():
            raise ValueError('ACE-Step configured bf16 runtime requires a CUDA GPU')
        if ':' in device:
            torch.cuda.set_device(device)
        # Upstream only recognizes the literal cuda for dtype and memory policy.
        device = 'cuda'
        policy = get_global_gpu_config()
        policy.max_duration_with_lm = 600
        policy.max_duration_without_lm = 600
        selected = dict(config)

        class LocalAceHandler(AceStepHandler):
            def _ensure_models_present(self, *, checkpoint_path, config_path, prefer_source, vae_variant=None):
                validate_checkpoints({**selected, 'checkpoint_root': str(checkpoint_path), 'model': config_path})
                return None

        self.dit = LocalAceHandler()
        status, success = self.dit.initialize_service(
            project_root=config.get('repo', ''), config_path=config.get('model', 'acestep-v15-base'),
            device=device, use_flash_attention=False, compile_model=False, offload_to_cpu=False,
            offload_dit_to_cpu=False, quantization=None, use_mlx_dit=False, vae_checkpoint='official')
        if not success:
            raise RuntimeError('ACE-Step DiT initialization failed: ' + str(status))
        self.lm = LLMHandler()
        status, success = self.lm.initialize(
            checkpoint_dir=str(Path(config['checkpoint_root']).resolve()),
            lm_model_path=config.get('lm_model', 'acestep-5Hz-lm-1.7B'), backend='pt',
            device=device, offload_to_cpu=False, dtype=torch.bfloat16)
        if not success or not self.lm.llm_initialized:
            raise RuntimeError('ACE-Step LM initialization failed: ' + str(status))

    def _settings(self):
        for name, default in (('steps', 50), ('flow_steps', 60)):
            value = self.config.get(name, default)
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 200:
                raise ValueError(f'ACE-Step {name} must be an integer between 1 and 200')
        if self.config.get('dtype', 'bf16') not in {'bf16', 'bfloat16'}:
            raise ValueError('ACE-Step dtype must be bf16')
        if self.config.get('max_duration', 600) != 600:
            raise ValueError('ACE-Step max_duration must be 600; no silent duration clamps')
        if self.config.get('offload_to_cpu', False) or self.config.get('offload_dit_to_cpu', False):
            raise ValueError('ACE-Step persistent runtime requires CPU offload disabled')
        for name, default in (('shift', 1), ('flow_shift', 3), ('cfg', 7)):
            value = self.config.get(name, default)
            if not finite(value) or value <= 0:
                raise ValueError(f'ACE-Step {name} must be positive and finite')

    def _validate_text_lengths(self, params):
        # Use the official formatter and tokenizer, including their headers.
        # Missing LM metadata reserves the longest normal field forms rather
        # than relying on N/A being shorter than the eventual music metadata.
        metas = {'bpm': params.bpm or 300, 'keyscale': params.keyscale or 'A♯ minor',
                 'timesignature': params.timesignature or '6', 'duration': params.duration}
        branches = [(params.caption, params.lyrics)]
        if params.flow_edit_morph:
            branches.append((params.flow_edit_source_caption, params.flow_edit_source_lyrics))
        instructions = [params.instruction]
        if params.thinking:
            instructions.append(self.dit.generate_instruction('cover'))
        for caption, lyrics in branches:
            for instruction in instructions:
                caption_text, lyric_text = self.dit.build_dit_inputs(
                    task=params.task_type, instruction=instruction, caption=caption, lyrics=lyrics,
                    metas=metas, vocal_language=params.vocal_language)
                for label, text, limit in (('caption', caption_text, 256), ('lyrics', lyric_text, 2048)):
                    tokens = self.dit.text_tokenizer(text, truncation=False, padding=False)['input_ids']
                    if len(tokens) > limit:
                        raise ValueError(f'ACE-Step formatted {label} exceeds {limit} tokens; shorten the text')

    def generate(self, request):
        from speech_agent.installation.provenance import model_provenance
        provenance = model_provenance('ace_step', self.config)
        import soundfile as sf

        instruction = request.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('ACE-Step instruction must be nonempty')
        seed = request.get('seed', 0)
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
            raise ValueError('ACE-Step seed must be an integer between 0 and 4294967295')
        operation = request.get('operation', 'text2music')
        source = request.get('source_path')
        source_duration = sf.info(source).duration if source is not None else None
        protocol = {'source_path', 'instruction', 'operation', 'seed', 'output_dir', 'deepseek', 'config', 'id', 'op'}
        arguments = {name: value for name, value in request.items() if name not in protocol}
        args = validate_operation(operation, source_duration, **arguments)
        reference = args.get('reference_audio_path')
        if reference is not None:
            if not Path(reference).is_file() or sf.info(reference).duration <= 0:
                raise ValueError('ACE-Step reference_audio_path must be a readable, nonempty audio file')
        self._settings()
        prepared = AcePromptEnhancer(self.pe_rules, request.get('deepseek', {})).enhance(
            {**request, **args})
        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        flow = operation == 'flow_edit'
        task = args['flow_conditioning'] if flow else operation
        music = {name: prepared[name] for name in ('caption', 'lyrics', 'instrumental', 'bpm',
                                                  'keyscale', 'timesignature', 'vocal_language')}
        # Upstream generate_music consumes lyrics, not its instrumental flag.
        if music['instrumental'] and not music['lyrics'].strip():
            music['lyrics'] = '[Instrumental]'
        params_kwargs = dict(
            task_type=task,
            instruction=self.dit.generate_instruction(task, track_name=args.get('track_name'),
                                                       complete_track_classes=args.get('track_classes')),
            src_audio=source, reference_audio=reference, **music, duration=args['target_duration'],
            seed=seed, inference_steps=self.config.get('flow_steps', 60) if flow else self.config.get('steps', 50),
            guidance_scale=self.config.get('cfg', 7),
            shift=self.config.get('flow_shift', 3) if flow else self.config.get('shift', 1),
            enable_normalization=False, fade_in_duration=0.0, fade_out_duration=0.0,
            thinking=operation == 'text2music', use_cot_metas=operation == 'text2music', use_cot_caption=False,
            use_cot_lyrics=False, use_cot_language=False,
            flow_edit_morph=flow, flow_edit_source_caption=prepared['source_caption'] if flow else '',
            flow_edit_source_lyrics=args.get('source_lyrics', '') if flow else '')
        if operation in {'repaint', 'lego'}:
            params_kwargs.update(repainting_start=args['start'], repainting_end=args['end'], chunk_mask_mode='explicit')
        if 'strength' in args:
            params_kwargs['audio_cover_strength'] = args['strength']
        params = GenerationParams(**params_kwargs)
        self._validate_text_lengths(params)
        generation_config = GenerationConfig(batch_size=1, allow_lm_batch=False, use_random_seed=False,
                                             seeds=[seed], audio_format='wav32')
        # The official path owns 48k stereo preprocessing, reference sampling, VAE,
        # FlowEdit, repaint/outpainting, and its waveform splice. Save its tensor
        # unchanged into an exclusively created file instead of reusing a hash name.
        result = generate_music(self.dit, self.lm, params, generation_config, save_dir=None)
        if not result.success:
            raise RuntimeError('ACE-Step inference failed: ' + str(result.error or result.status_message))
        if len(result.audios) != 1:
            raise ValueError('ACE-Step must return exactly one audio result')
        output = result.audios[0]
        wave, rate = output['tensor'], output['sample_rate']
        if wave is None or wave.ndim != 2 or wave.shape[0] != 2 or rate != 48000:
            raise ValueError('ACE-Step must return stereo 48 kHz audio')
        path = save_wave(wave, rate, request['output_dir'], 'ace-step')
        metadata = {'engine': 'ACE-Step 1.5', 'model': self.config.get('model', 'acestep-v15-base'),
                    'source_commit': provenance.get('source_commit'),
                    'model_revision': provenance.get('model_revision'),
                    'common_revision': provenance.get('common_revision'),
                    'operation': operation, 'official_task': task,
                    'seed': seed, 'steps': params.inference_steps, 'shift': params.shift,
                    'guidance_scale': params.guidance_scale, 'sample_rate': rate, 'channels': 2,
                    'target_duration': args['target_duration'], 'actual_duration': wave.shape[-1] / rate,
                    'instruction': instruction, 'caption': prepared['caption'], 'lyrics': music['lyrics'],
                    'pe': prepared['metadata']}
        if result.extra_outputs.get('lm_metadata') is not None:
            metadata['lm_metadata'] = result.extra_outputs['lm_metadata']
        for key in ('start', 'end', 'track_name', 'track_classes', 'strength', 'flow_conditioning',
                    'source_description', 'source_lyrics'):
            if key in args:
                metadata[key] = args[key]
        if operation == 'lego':
            partial = args['start'] > 0 or args['end'] < source_duration
            metadata['output_scope'] = 'generated_track_with_unedited_source_regions' if partial else 'single_generated_stem'
        if operation in {'repaint', 'lego'}:
            metadata['source_offset_in_output'] = max(0, -args['start'])
        if operation == 'extract':
            metadata['output_scope'] = 'single_generated_stem'
        return {'audio_path': path, 'metadata': metadata}
