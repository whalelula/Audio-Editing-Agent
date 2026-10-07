"""Resolve one ACE CUDA device before importing any CUDA-aware model libraries."""
from __future__ import annotations

import re


def isolate_cuda_device(device, environment):
    """Return a copied environment exposing only the requested logical CUDA device.

    CUDA indices are relative to inherited CUDA_VISIBLE_DEVICES. Keeping its
    selected token (including UUID/MIG identifiers) preserves that mapping while
    making the model's device 'cuda' mean logical zero in every new thread.
    """
    if not isinstance(device, str) or not re.fullmatch(r'cuda(?::[0-9]+)?', device):
        raise ValueError('ACE-Step device must be cuda or cuda:N with a nonnegative index')
    index = int(device.split(':')[1]) if ':' in device else 0
    inherited = environment.get('CUDA_VISIBLE_DEVICES')
    if inherited is None:
        selected = str(index)
    else:
        visible = [token.strip() for token in inherited.split(',')]
        if (not visible or any(not re.fullmatch(r'(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/_-]+)', token)
                               for token in visible) or len(set(visible)) != len(visible)):
            raise ValueError('ACE-Step inherited CUDA_VISIBLE_DEVICES is disabled or invalid')
        if index >= len(visible):
            raise ValueError(f'ACE-Step {device} is outside inherited CUDA_VISIBLE_DEVICES')
        selected = visible[index]
    return {**environment, 'CUDA_VISIBLE_DEVICES': selected}


def create_runtime(config):
    """Set CUDA visibility before importing a runtime that may import Torch."""
    import os
    isolated = isolate_cuda_device(config.get('device', 'cuda'), os.environ)
    os.environ['CUDA_VISIBLE_DEVICES'] = isolated['CUDA_VISIBLE_DEVICES']
    from .runtime import AceRuntime
    return AceRuntime({**config, 'device': 'cuda:0'})
