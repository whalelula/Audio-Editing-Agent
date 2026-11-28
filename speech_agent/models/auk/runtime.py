"""AuK inference runtime."""
import json
import math
import os

from speech_agent.models.errors import InvalidModelRequest

from .contracts import validate_edit_task
from ..output import save_wave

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
            raise InvalidModelRequest('PE must supply a positive finite generation duration')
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
            'cfg_strength': float(self.config.get('cfg_strength', 2.0)),
        }}

    def edit(self, request):
        from auk.infer.pe import ASRCall, PromptEnhancer, UnsupportedRequestError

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
        try:
            prepared_input = enhancer.prepare(request['instruction'], request['source_path'],
                                              target_duration=request.get('target_duration'))
        except (UnsupportedRequestError, json.JSONDecodeError) as exc:
            raise InvalidModelRequest(str(exc)) from exc
        with prepared_input as prepared:
            validate_edit_task(prepared.task_type, request.get('operation','edit'))
            if prepared.gen_seconds is None or not math.isfinite(prepared.gen_seconds) or prepared.gen_seconds<=0:
                raise InvalidModelRequest('PE must supply a positive finite generation duration')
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
