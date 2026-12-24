"""Persistent GPU worker for MOSS-Audio evaluation judge (JSONL over stdin/stdout)."""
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


def _build_prompt(
    system_prompt: str,
    user_prefix: str,
    question: str,
    choices: list[str],
    audio_labels: list[str],
) -> str:
    audio_lines = [f"{label}: <|audio_bos|><|AUDIO|><|audio_eos|>" for label in audio_labels]
    body_parts = []
    if audio_lines:
        body_parts.append("\n".join(audio_lines))
    body_parts.append(f"{user_prefix}\n\nQuestion:\n{question}\n\nChoices:\n{_format_choices(choices)}")
    user_body = "\n\n".join(body_parts)
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_body}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def main() -> int:
    # Reserve FD 1 strictly for JSONL protocol; redirect all stray stdout prints to stderr.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

    def send(obj: dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto_out.flush()

    parser = argparse.ArgumentParser(description="Persistent MOSS-Audio GPU judge worker.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--enable-time-marker", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    try:
        repo_dir = str(args.repo_dir.resolve())
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)

        import torch
        from src.modeling_moss_audio import MossAudioModel
        from src.processing_moss_audio import MossAudioProcessor

        checkpoint = str(args.checkpoint.resolve())
        device = args.device if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

        print(f"Loading MOSS-Audio from {checkpoint} onto {device} ({dtype})...", file=sys.stderr, flush=True)
        model = MossAudioModel.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            dtype=dtype,
            device_map=device,
        )
        model.eval()

        processor = MossAudioProcessor.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            enable_time_marker=bool(args.enable_time_marker),
        )
        mel_sr = int(processor.config.mel_sr)
        print(f"MOSS-Audio ready (mel_sr={mel_sr}, time_marker={args.enable_time_marker}).", file=sys.stderr, flush=True)
        send({"type": "ready", "device": device, "checkpoint": checkpoint})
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
            system_prompt = str(req["system_prompt"])
            user_prefix = str(req["user_prefix"])
            question = str(req["question"])
            choices = list(req["choices"])
            audio_paths = list(req.get("audio_paths") or [])
            audio_labels = list(req.get("audio_labels") or [])
            temperature = float(req.get("temperature", 0.7))
            max_new_tokens = int(req.get("max_new_tokens", 1024))

            audios = [_load_audio_mono(p, target_sr=mel_sr) for p in audio_paths]
            prompt = _build_prompt(system_prompt, user_prefix, question, choices, audio_labels)

            if audios:
                inputs = processor(text=prompt, audios=audios, return_tensors="pt")
                inputs = inputs.to(model.device)
                if inputs.get("audio_data") is not None:
                    inputs["audio_data"] = inputs["audio_data"].to(model.dtype)
                inputs["audio_input_mask"] = inputs["input_ids"] == processor.audio_token_id
            else:
                input_ids = processor._base_tokenizer.encode(prompt, add_special_tokens=False)
                inputs = {
                    "input_ids": torch.tensor([input_ids], dtype=torch.long, device=model.device),
                    "attention_mask": torch.ones((1, len(input_ids)), dtype=torch.long, device=model.device),
                }

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "num_beams": 1,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
            else:
                gen_kwargs.update({"do_sample": False})

            with torch.inference_mode():
                generated_ids = model.generate(**inputs, **gen_kwargs)

            input_len = int(inputs["input_ids"].shape[1])
            text = processor.decode(generated_ids[0, input_len:], skip_special_tokens=True)

            del inputs, generated_ids, audios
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
