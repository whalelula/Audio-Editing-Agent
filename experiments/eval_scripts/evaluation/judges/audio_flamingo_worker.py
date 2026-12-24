"""Persistent GPU worker for Audio-Flamingo-Next evaluation judge (JSONL over stdin/stdout)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import Any


def _load_audio_mono(path: str, target_sr: int = 16000):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio = None
    sr = None
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = data.mean(axis=1)
    except Exception:
        try:
            import librosa
            audio, sr = librosa.load(path, sr=target_sr, mono=True)
            audio = np.asarray(audio, dtype=np.float32)
        except Exception:
            proc = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-i", path,
                    "-ac", "1", "-ar", str(target_sr),
                    "-f", "f32le", "-",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            sr = target_sr

    if audio is None or audio.size == 0:
        return np.zeros(int(target_sr * 0.1), dtype=np.float32)

    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        audio = resample_poly(audio, up, down).astype(np.float32)
    else:
        audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        return np.zeros(int(target_sr * 0.1), dtype=np.float32)
    return audio


def _format_choices(choices: list[str]) -> str:
    return "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))


def _prepare_multi_audio_inputs(
    *,
    processor: Any,
    model: Any,
    system_prompt: str,
    user_prefix: str,
    question: str,
    choices: list[str],
    audio_paths: list[str],
    audio_labels: list[str],
) -> dict[str, Any]:
    import torch

    sr = int(getattr(processor.feature_extractor, "sampling_rate", 16000))
    chunk_length = int(getattr(processor.feature_extractor, "chunk_length", 30))
    max_audio_len = int(getattr(processor, "max_audio_len", 1800))
    window_size = sr * chunk_length
    max_windows = max(1, max_audio_len // chunk_length)

    flat_chunks = []
    per_clip_windows: list[int] = []
    for path in audio_paths:
        wav = _load_audio_mono(path, target_sr=sr)
        n_samples = int(wav.shape[0])
        n_win = max(1, (n_samples + window_size - 1) // window_size)
        if n_win > max_windows:
            n_win = max_windows
        per_clip_windows.append(n_win)
        time_cap = min(n_samples, n_win * window_size)
        for i in range(n_win):
            start = i * window_size
            end = min((i + 1) * window_size, time_cap)
            flat_chunks.append(wav[start:end])

    audio_bos = getattr(processor, "audio_bos_token", "")
    audio_eos = getattr(processor, "audio_eos_token", "")
    audio_tok = getattr(processor, "audio_token", "<sound>")

    input_features = None
    input_features_mask = None
    clip_token_lens: list[int] = []

    if flat_chunks:
        fe_out = processor.feature_extractor(
            flat_chunks,
            sampling_rate=sr,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_features = fe_out["input_features"]
        input_features_mask = fe_out["attention_mask"]

        # Use the audio tower's exact downsampling length formula so n_audio_tokens == n_audio_features always holds.
        audio_tower = getattr(model, "audio_tower", None)
        if audio_tower is None:
            audio_tower = model.model.audio_tower
        _, post_lengths = audio_tower._get_feat_extract_output_lengths(
            input_features_mask.sum(-1).to(torch.long)
        )
        offset = 0
        for n_win in per_clip_windows:
            clip_tokens = int(post_lengths[offset : offset + n_win].sum().item())
            clip_token_lens.append(clip_tokens)
            offset += n_win

    audio_lines = []
    for label, n_tok in zip(audio_labels, clip_token_lens):
        span = f"{audio_bos}{audio_tok * n_tok}{audio_eos}"
        audio_lines.append(f"{label}: {span}")

    body_parts = []
    if audio_lines:
        body_parts.append("\n".join(audio_lines))
    body_parts.append(f"{user_prefix}\n\nQuestion:\n{question}\n\nChoices:\n{_format_choices(choices)}")
    user_body = "\n\n".join(body_parts)

    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_body}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    tok_out = processor.tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
    )
    batch: dict[str, Any] = {
        "input_ids": tok_out["input_ids"].to(model.device),
        "attention_mask": tok_out["attention_mask"].to(model.device),
    }

    if input_features is not None and input_features_mask is not None:
        n_audio_toks = int((batch["input_ids"] == model.config.audio_token_id).sum().item())
        expected_toks = sum(clip_token_lens)
        if n_audio_toks != expected_toks:
            raise ValueError(
                f"Audio-Flamingo audio token mismatch: tokenized={n_audio_toks}, expected={expected_toks}"
            )
        batch["input_features"] = input_features.to(device=model.device, dtype=model.dtype)
        batch["input_features_mask"] = input_features_mask.to(device=model.device)

    return batch


def main() -> int:
    # Reserve FD 1 strictly for JSONL protocol; redirect all stray stdout prints to stderr.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

    def send(obj: dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto_out.flush()

    parser = argparse.ArgumentParser(description="Persistent Audio-Flamingo GPU judge worker.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoProcessor, AutoConfig

        checkpoint = str(args.checkpoint.resolve())
        device = args.device if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

        cfg = AutoConfig.from_pretrained(checkpoint)
        model_type = getattr(cfg, "model_type", "")
        print(
            f"Loading Audio-Flamingo ({model_type}) from {checkpoint} onto {device} ({dtype})...",
            file=sys.stderr,
            flush=True,
        )

        if model_type == "musicflamingo":
            from transformers import MusicFlamingoForConditionalGeneration as ModelCls
        elif model_type == "audioflamingo3":
            from transformers import AudioFlamingo3ForConditionalGeneration as ModelCls
        else:
            from transformers import AutoModelForImageTextToText as ModelCls

        processor = AutoProcessor.from_pretrained(checkpoint)
        model = ModelCls.from_pretrained(
            checkpoint,
            dtype=dtype,
            device_map=device,
        )
        model.eval()
        print(f"Audio-Flamingo ready (class={ModelCls.__name__}).", file=sys.stderr, flush=True)
        send({"type": "ready", "device": device, "checkpoint": checkpoint, "model_type": model_type})
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        send({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 1

    request_count = 0
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            send({"id": None, "ok": False, "error": f"invalid_json: {exc}"})
            continue
        if req.get("cmd") == "shutdown":
            break

        req_id = req.get("id")
        try:
            batch = _prepare_multi_audio_inputs(
                processor=processor,
                model=model,
                system_prompt=str(req["system_prompt"]),
                user_prefix=str(req["user_prefix"]),
                question=str(req["question"]),
                choices=list(req["choices"]),
                audio_paths=list(req.get("audio_paths") or []),
                audio_labels=list(req.get("audio_labels") or []),
            )
            temperature = float(req.get("temperature", 0.7))
            max_new_tokens = int(req.get("max_new_tokens", 1024))

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "repetition_penalty": 1.1,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
            else:
                gen_kwargs.update({"do_sample": False})

            with torch.inference_mode():
                generated = model.generate(**batch, **gen_kwargs)

            prompt_len = int(batch["input_ids"].shape[1])
            completion = generated[:, prompt_len:]
            text = processor.batch_decode(
                completion,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            del batch, generated, completion
            request_count += 1
            if request_count % 25 == 0 and torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()

            send({"id": req_id, "ok": True, "text": text})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
            send({"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
