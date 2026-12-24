"""Backward-compatible alias pointing to Version 1 (Qwen3-Omni) MMAE evaluation."""
from __future__ import annotations

import sys
from evaluation.v1 import mmae as _v1_mmae

if __name__ == "__main__":
    raise SystemExit(_v1_mmae.main())

sys.modules[__name__] = _v1_mmae
