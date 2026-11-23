"""Lightweight SheetSage2 request validation."""
from __future__ import annotations

import math

SOURCE_REVISION = '1647252d68b70cbead046ffd3f7caf036dde47ee'
WEIGHT_REVISION = 'b83c3d79a6d98bcffaf8f9ed112c90aa887887bc'
MERT_REVISION = 'd8ba1c745e733b3908ce6ad16ebeb17ac7600a42'
PRESETS = ('default', 'paper')


def validate_request(*, melody_only=False, preset='default', max_seconds=None):
    if not isinstance(melody_only, bool):
        raise ValueError('SheetSage2 melody_only must be a boolean')
    if preset not in PRESETS:
        raise ValueError('SheetSage2 preset must be default or paper')
    if max_seconds is not None and (isinstance(max_seconds, bool)
            or not isinstance(max_seconds, (int, float))
            or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('SheetSage2 max_seconds must be positive and finite')
    return {'melody_only': melody_only, 'preset': preset, 'max_seconds': max_seconds}
