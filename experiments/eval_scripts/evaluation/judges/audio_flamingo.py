"""Audio-Flamingo local GPU judge backed by an isolated persistent worker subprocess."""
from __future__ import annotations

from pathlib import Path

from .base import SubprocessJudge

DEFAULT_AF_PYTHON = Path("/mnt/data4/zhangjunan/miniconda3/envs/eval-audio-flamingo/bin/python")
DEFAULT_AF_CHECKPOINT = Path("/mnt/data4/zhangjunan/workspace/wanglu/models/audio-flamingo-next-hf")
DEFAULT_FFMPEG_DIR = Path("/mnt/data4/zhangjunan/workspace/wanglu/editing-agent-all-modality/.runtime/tools/ffmpeg-7.0.2-amd64-static")


class AudioFlamingoJudge(SubprocessJudge):
    def __init__(
        self,
        *,
        python_bin: Path = DEFAULT_AF_PYTHON,
        checkpoint: Path = DEFAULT_AF_CHECKPOINT,
        device: str = "cuda:0",
        startup_timeout: float = 600.0,
        timeout: float = 300.0,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
    ):
        worker_script = Path(__file__).resolve().parent / "audio_flamingo_worker.py"
        worker_args = [
            "--checkpoint", str(checkpoint),
            "--device", device,
        ]
        extra_env = {}
        if DEFAULT_FFMPEG_DIR.is_dir():
            import os
            extra_env["PATH"] = f"{DEFAULT_FFMPEG_DIR}:{os.environ.get('PATH', '')}"
        super().__init__(
            name="audio-flamingo",
            model_id=Path(checkpoint).name,
            python_bin=python_bin,
            worker_script=worker_script,
            worker_args=worker_args,
            startup_timeout=startup_timeout,
            request_timeout=timeout,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            extra_env=extra_env,
        )
