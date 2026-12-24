"""MOSS-Audio local GPU judge backed by an isolated persistent worker subprocess."""
from __future__ import annotations

from pathlib import Path

from .base import SubprocessJudge

DEFAULT_MOSS_PYTHON = Path("/mnt/data4/zhangjunan/miniconda3/envs/eval-moss-audio/bin/python")
DEFAULT_MOSS_CHECKPOINT = Path("/mnt/data4/zhangjunan/workspace/wanglu/models/MOSS-Audio-8B-Instruct")
DEFAULT_MOSS_REPO = Path("/mnt/data4/zhangjunan/workspace/wanglu/models/MOSS-Audio-src")
DEFAULT_FFMPEG_DIR = Path("/mnt/data4/zhangjunan/workspace/wanglu/editing-agent-all-modality/.runtime/tools/ffmpeg-7.0.2-amd64-static")


class MossAudioJudge(SubprocessJudge):
    def __init__(
        self,
        *,
        python_bin: Path = DEFAULT_MOSS_PYTHON,
        checkpoint: Path = DEFAULT_MOSS_CHECKPOINT,
        repo_dir: Path = DEFAULT_MOSS_REPO,
        device: str = "cuda:0",
        enable_time_marker: bool = True,
        startup_timeout: float = 600.0,
        timeout: float = 300.0,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
    ):
        worker_script = Path(__file__).resolve().parent / "moss_audio_worker.py"
        worker_args = [
            "--checkpoint", str(checkpoint),
            "--repo-dir", str(repo_dir),
            "--device", device,
            "--enable-time-marker" if enable_time_marker else "--no-enable-time-marker",
        ]
        extra_env = {}
        if DEFAULT_FFMPEG_DIR.is_dir():
            import os
            extra_env["PATH"] = f"{DEFAULT_FFMPEG_DIR}:{os.environ.get('PATH', '')}"
        super().__init__(
            name="moss-audio",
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
