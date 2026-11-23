"""YuE2 local assets and pinned-source validation."""
from pathlib import Path

from .contracts import SOURCE_REVISION


def validate_config(config):
    if config.get('source_revision', SOURCE_REVISION) != SOURCE_REVISION:
        raise ValueError('yue2.source_revision must match the pinned official source')
    if config.get('device', 'cuda').startswith('cuda') and config.get('dtype', 'bf16') != 'bf16':
        raise ValueError('YuE2 CUDA inference requires bf16')
    if config.get('backend', 'torch') not in {'torch', 'torch-eager', 'vllm'}:
        raise ValueError('yue2.backend must be torch, torch-eager or vllm')
    if config.get('quantization', 'none') not in {'none', 'fp8'}:
        raise ValueError('yue2.quantization must be none or fp8')
    budget = config.get('memory_budget_gib', 24)
    if not isinstance(budget, (int, float)) or isinstance(budget, bool) or budget <= 0:
        raise ValueError('yue2.memory_budget_gib must be positive')


def asset_checks(config):
    checks = []
    for field, files in {
        'model_path': ('config.json', 'model.safetensors', 'qwen.tiktoken'),
        'vae_path': ('config.json', 'model.safetensors'),
    }.items():
        value = config.get(field)
        root = Path(value) if value else None
        valid = root is not None and root.is_dir() and all(
            (root/name).is_file() and (root/name).stat().st_size > 0 for name in files)
        checks.append({'name': f'yue2.{field}', 'ok': valid,
                       'detail': value or f'Set yue2.{field} to the downloaded snapshot'})
    return checks


def weight_provenance(config, lock):
    from speech_agent.installation.provenance import snapshot_revision
    result = {}
    for field, label in (('model_path', 'model'), ('vae_path', 'vae')):
        root = Path(config[field]) if config.get(field) else None
        expected = lock.get(label, {}).get('revision')
        if root is not None and expected:
            revision = snapshot_revision(
                [root/'config.json', root/'model.safetensors'], expected)
            if revision:
                result[label + '_revision'] = revision
    return result
