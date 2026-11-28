"""Whole-source MOSS inference with timestamps relative to the input recording."""
from __future__ import annotations

import math
import re

from speech_agent.models.errors import InvalidModelOutput

MODEL_NAME = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
PROMPT = ("Transcribe the audio. For each segment, give its start timestamp, speaker label "
          "([S01], [S02], etc.), spoken text and end timestamp.")
_SECONDS = r"[0-9]+(?:\.[0-9]+)?"
_SEGMENT = re.compile(
    rf"\s*\[({_SECONDS})\]\s*\[(S[0-9]+)\](.*?)\[({_SECONDS})\]\s*", re.DOTALL
)


def parse_segments(raw_text, duration):
    """Consume the entire decoded answer, including adjacent or overlapping turns."""
    segments = []
    pos = 0
    while pos < len(raw_text):
        match = _SEGMENT.match(raw_text, pos)
        if not match:
            raise InvalidModelOutput(f"Invalid MOSS segment at character {pos}: {raw_text!r}")
        start, speaker, words, end = match.groups()
        start, end, words = float(start), float(end), words.strip()
        if not words or re.search(r"\[S[0-9]+\]", words):
            raise InvalidModelOutput(f"Missing speech or unpaired speaker label at character {pos}: {raw_text!r}")
        if not 0 <= start < end <= duration:
            raise InvalidModelOutput(f"Invalid segment times for {duration:g}s of audio: {raw_text!r}")
        if segments and start < segments[-1]["start_seconds"]:
            raise InvalidModelOutput(f"Segment start times are out of order: {raw_text!r}")
        segments.append(dict(speaker=speaker, start_seconds=start, end_seconds=end, text=words))
        pos = match.end()
    if not segments:
        raise InvalidModelOutput(f"No MOSS segments in the generated text: {raw_text!r}")
    return segments


def prepare_audio(path, target_rate):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("MOSS source audio must be nonempty and finite")
    mono = audio.mean(axis=1)
    if rate != target_rate:
        divisor = math.gcd(rate, target_rate)
        mono = resample_poly(mono, target_rate // divisor, rate // divisor)
    return mono, dict(source_sample_rate=rate, source_channels=audio.shape[1],
                      source_frames=len(audio), model_sample_rate=target_rate)


class MossTranscribeRuntime:
    def __init__(self, config):
        self.config = config
        self.model = None

    def preload(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        checkpoint = self.config["checkpoint"]
        options = dict(trust_remote_code=True, local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(checkpoint, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", **options
        ).to(self.config["device"]).eval()

    def transcribe(self, request):
        import torch

        self.preload()
        rate = self.processor.feature_extractor.sampling_rate
        audio, parameters = prepare_audio(request["source_path"], rate)
        duration = parameters["source_frames"] / parameters["source_sample_rate"]
        messages = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": PROMPT}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        limit = self.config.get("max_new_tokens", self.model.generation_config.max_new_tokens)
        device = self.model.device
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
            inputs = self.processor(text=prompt, audio=[audio], return_tensors="pt").to(device)
            generated = self.model.generate(**{key: inputs[key] for key in (
                "input_ids", "attention_mask", "input_features", "audio_feature_lengths", "audio_chunk_mapping"
            )}, max_new_tokens=limit, do_sample=False)
        tokens = generated[0, inputs.input_ids.shape[1]:]
        raw_text = self.processor.tokenizer.decode(tokens, skip_special_tokens=True)
        if not len(tokens) or tokens[-1].item() != self.model.generation_config.eos_token_id:
            raise InvalidModelOutput(f"MOSS generation ended without EOS after {len(tokens)} tokens "
                                     f"(max_new_tokens={limit}): {raw_text!r}")
        return dict(model=MODEL_NAME, raw_text=raw_text, segments=parse_segments(raw_text, duration),
                    audio_seconds=duration, parameters=dict(parameters, checkpoint=self.config["checkpoint"],
                    device=str(device), prompt=PROMPT, max_new_tokens=limit, generated_tokens=len(tokens)))
