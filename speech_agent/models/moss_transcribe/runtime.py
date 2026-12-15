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


_TOLERANT_TURN = re.compile(
    rf"\[({_SECONDS})(?:\s*,\s*({_SECONDS}))?\]\s*\[(S[0-9]+)\](.*?)(?=\[(?:{_SECONDS})\s*(?:,\s*(?:{_SECONDS})\s*)?\]\s*\[S[0-9]+\]|\Z)",
    re.DOTALL,
)
_TRAILING_END = re.compile(rf"\[({_SECONDS})\]\s*$")
_ONLY_TIMESTAMP = re.compile(r"^[\s\[\]0-9:.,-]+$")


def _parse_segments_tolerant(raw_text, duration):
    """Best-effort recovery for slightly malformed MOSS output when moss_tolerant_parse is enabled."""
    raw_turns = []
    for match in _TOLERANT_TURN.finditer(raw_text):
        start_s, inline_end_s, speaker, body = match.groups()
        start = float(start_s)
        end = float(inline_end_s) if inline_end_s is not None else None
        approx = inline_end_s is not None
        end_m = _TRAILING_END.search(body)
        if end_m:
            end = float(end_m.group(1))
            body = body[:end_m.start()]
        words = re.sub(r"\[S[0-9]+\]", "", body).strip()
        if not words or _ONLY_TIMESTAMP.match(words):
            continue
        if end is not None and end <= start:
            # Drop degenerate zero/negative-length hallucinations like [0, 0]
            if inline_end_s is not None:
                continue
            end = None
            approx = True
        raw_turns.append((start, end, speaker, words, approx))

    segments = []
    for idx, (start, end, speaker, words, approx) in enumerate(raw_turns):
        if start < 0:
            start = 0.0
            approx = True
        if start >= duration:
            continue
        if end is None:
            next_start = raw_turns[idx + 1][0] if idx + 1 < len(raw_turns) else duration
            end = min(duration, next_start if next_start > start else duration)
            approx = True
        elif end > duration:
            end = duration
            approx = True
        if not (0 <= start < end <= duration):
            continue
        if segments and start < segments[-1]["start_seconds"]:
            continue
        seg = dict(speaker=speaker, start_seconds=start, end_seconds=end, text=words)
        if approx:
            seg["approximate"] = True
        segments.append(seg)
    if not segments and duration > 0:
        # Fallback for timestamp-omitted outputs such as "[S01] Do you mind if I take the first shower?"
        spk_m = re.search(r"\[(S[0-9]+)\]", raw_text)
        cleaned = re.sub(r"\[(?:S[0-9]+|" + _SECONDS + r"(?:\s*,\s*" + _SECONDS + r")?)\]", " ", raw_text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if spk_m and cleaned and not _ONLY_TIMESTAMP.match(cleaned):
            segments.append(dict(
                speaker=spk_m.group(1),
                start_seconds=0.0,
                end_seconds=duration,
                text=cleaned,
                approximate=True,
            ))
    if not segments:
        # Pure non-speech / degenerate speaker-tag hallucination loops (e.g. "1] [[S01] [[S01] ...")
        # contain no real spoken text once tags/timestamps/brackets are stripped: return empty transcript.
        residual = re.sub(r"\[(?:S[0-9]+|" + _SECONDS + r"(?:\s*,\s*" + _SECONDS + r")?)\]", " ", raw_text)
        residual = re.sub(r"[\[\]\s]+", " ", residual).strip()
        if not residual or _ONLY_TIMESTAMP.match(residual):
            return []
        raise InvalidModelOutput(f"No valid MOSS segments in tolerant parse for {duration:g}s audio: {raw_text!r}")
    return segments


def parse_segments(raw_text, duration, *, tolerant=False):
    """Consume the entire decoded answer, including adjacent or overlapping turns."""
    try:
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
    except InvalidModelOutput:
        if not tolerant:
            raise
        return _parse_segments_tolerant(raw_text, duration)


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
        tolerant = bool(request.get("tolerant", False))
        return dict(model=MODEL_NAME, raw_text=raw_text, segments=parse_segments(raw_text, duration, tolerant=tolerant),
                    audio_seconds=duration, parameters=dict(parameters, checkpoint=self.config["checkpoint"],
                    device=str(device), prompt=PROMPT, max_new_tokens=limit, generated_tokens=len(tokens)))
