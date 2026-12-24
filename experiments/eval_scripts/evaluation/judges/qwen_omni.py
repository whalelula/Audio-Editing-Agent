"""Qwen3-Omni API judge (SiliconFlow / OpenAI-compatible endpoint)."""
from __future__ import annotations

from typing import Iterable

from evaluation.v1.mmae import QwenOmniJudge as _V1QwenOmniJudge


class QwenOmniJudge(_V1QwenOmniJudge):
    name = "qwen3-omni"

    def __init__(
        self,
        base_urls: Iterable[str],
        model: str,
        timeout: float,
        api_key: str | None = None,
    ):
        super().__init__(base_urls=base_urls, model=model, timeout=timeout, api_key=api_key)
        self.model_id = model
