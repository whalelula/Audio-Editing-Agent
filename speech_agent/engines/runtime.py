"""Imported only inside an engine process (or lightweight helper tests)."""
from __future__ import annotations

import os
import math
from pathlib import Path
import uuid


def validate_edit_task(task_type, operation='edit'):
    if task_type in {'speed_edit', 'volume_edit', 'pitch_edit'}:
        raise ValueError(f'{task_type} belongs to planning DSP, not editing')
    if task_type in {'separate_speech', 'extract_vocals'}:
        raise ValueError(f'{task_type} belongs to sam-separation-tool')
    allowed = {'content_edit', 'emotion_edit', 'voice_edit', 'accent_edit',
               'nonverbal_edit', 'whisper_edit', 'enhance_speech', 'improve_quality'}
    if operation == 'edit' and task_type in allowed:
        return
    if operation in {'instruct_tts', 'zero_shot_tts'} and task_type == operation:
        return
    raise ValueError(f'PE task {task_type} does not match requested input role {operation}')


def save_wave(wave, sample_rate, output_dir, label):
    import numpy as np
    import soundfile as sf

    if hasattr(wave, 'detach'):
        wave = wave.detach().float().cpu().numpy()
    array = np.asarray(wave, dtype=np.float32)
    if array.ndim == 2 and array.shape[0] <= 2:
        array = array.T
    if array.ndim not in (1, 2) or not array.size or not np.isfinite(array).all():
        raise ValueError('Engine returned empty or nonfinite audio')
    destination = Path(output_dir).resolve() / f'{label}-{uuid.uuid4().hex}.wav'
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids overwriting any existing asset even on UUID collision.
    with destination.open('xb') as stream:
        sf.write(stream, array, int(sample_rate), format='WAV', subtype='FLOAT')
    return str(destination)


class AukRuntime:
    def __init__(self, config):
        from auk.infer.infer_auk import AukInfer
        self.config = config
        self.model = AukInfer(
            config_path=config['config'], ckpt_path=config['checkpoint'],
            qwen_path=config['qwen_path'], device=config['device'],
            dtype=config.get('dtype', 'bf16'),
        )
        # Upstream keeps the multimodal encoder and DiT in float32 even for bf16
        # autocast. Their cached casts exceed 24 GB; use the configured storage dtype.
        import torch
        storage_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}
        self.model.model.to(dtype=storage_dtype[config.get('dtype', 'bf16')])
        if str(config['device']).startswith('cuda'):
            torch.cuda.empty_cache()

    def _generate(self, source, instruction, output_dir, seed, duration=None):
        if (duration is None and source is None) or (duration is not None and (not math.isfinite(duration) or duration <= 0)):
            raise ValueError('PE must supply a positive finite generation duration')
        content = [{'type': 'text', 'text': instruction}]
        if source is not None:
            content.append({'type': 'audio', 'audio': source})
        messages = [{'role': 'user', 'content': content}]
        audio, sample_rate = self.model.generate(
            messages, audio=source, gen_seconds=duration, seed=int(seed),
            nfe=int(self.config.get('nfe', 32)),
            cfg_strength=float(self.config.get('cfg_strength', 2.0)),
        )
        path = save_wave(audio, sample_rate, output_dir, 'edited')
        return {'edited_path': path, 'metadata': {
            'engine': 'AuK', 'checkpoint': self.config['checkpoint'], 'seed': int(seed),
            'sample_rate': sample_rate, 'instruction': instruction,
            'nfe': int(self.config.get('nfe', 32)),
        }}

    def edit(self, request):
        from auk.infer.pe import ASRCall, PromptEnhancer

        transcript = request.get('transcript')

        class SuppliedASR:
            def transcribe(self, audio_path):
                return ASRCall(model=request['asr_backend']['model'], text=transcript, language=None, raw_response=None)

        class WholeSamplePE(PromptEnhancer):
            # The stock PE VAD crops some tasks. V1's indivisible source is the whole asset.
            def _resolve_audio_duration(self, task_type, operation_subtype, audio_path, original_duration):
                return None, original_duration

        llm = request['deepseek']
        enhancer = WholeSamplePE(
            llm_api_key=os.environ[llm.get('api_key_env', 'DEEPSEEK_API_KEY')],
            llm_base_url=llm.get('base_url', 'https://api.deepseek.com'),
            llm_model=llm.get('model', 'deepseek-chat'),
            llm_timeout=int(llm.get('timeout', 120)), asr_provider=SuppliedASR(),
        )
        with enhancer.prepare(request['instruction'], request['source_path'],
                              target_duration=request.get('target_duration')) as prepared:
            validate_edit_task(prepared.task_type, request.get('operation','edit'))
            if prepared.gen_seconds is None or not math.isfinite(prepared.gen_seconds) or prepared.gen_seconds<=0:
                raise ValueError('PE must supply a positive finite generation duration')
            # Always pass the full immutable source, never PE's possible processed/cropped audio.
            result = self._generate(request['source_path'], prepared.instruction,
                                    request['output_dir'], request['seed'], prepared.gen_seconds)
            result['metadata']['pe'] = prepared.debug_dict(include_raw_responses=False)
            result['metadata']['pe']['audio'] = request['source_path']
            result['metadata']['operation'] = prepared.task_type
            result['metadata']['target_duration'] = prepared.gen_seconds
            if request.get('asr_backend') and transcript is not None:
                result['metadata']['asr_backend'] = request['asr_backend']
            return result

def load_sam_judge(repo):
    # Upstream eval.metrics.__init__ eagerly imports unrelated metrics using script-local
    # absolute imports. Load only the official judge module, without editing upstream.
    import importlib.util
    spec = importlib.util.spec_from_file_location('speech_agent_sam_judge', Path(repo) / 'eval/metrics/judge.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Judge
