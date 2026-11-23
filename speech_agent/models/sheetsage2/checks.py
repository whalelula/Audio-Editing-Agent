"""SheetSage2 adapter and parent-model asset checks."""
from pathlib import Path

from .contracts import MERT_REVISION, SOURCE_REVISION, WEIGHT_REVISION


def validate_config(config):
    if config.get('source_revision', SOURCE_REVISION) != SOURCE_REVISION:
        raise ValueError('sheetsage2.source_revision must match the pinned official integration')
    if config.get('weight_revision', WEIGHT_REVISION) != WEIGHT_REVISION:
        raise ValueError('sheetsage2.weight_revision must match the pinned model snapshot')
    if config.get('mert_revision', MERT_REVISION) != MERT_REVISION:
        raise ValueError('sheetsage2.mert_revision must match the parent revision required by its config')
    if config.get('dtype', 'bf16') not in {'bf16', 'fp32'}:
        raise ValueError('sheetsage2.dtype must be bf16 or fp32')


def asset_checks(config):
    checks = []
    for field, files in {
        'checkpoint': ('config.json', 'model.safetensors', 'modeling_sheetsage2.py'),
        'base_model_path': ('config.json', 'model.safetensors', 'modeling_mert2.py'),
    }.items():
        value = config.get(field)
        root = Path(value) if value else None
        valid = root is not None and root.is_dir() and all(
            (root/name).is_file() and (root/name).stat().st_size > 0 for name in files)
        checks.append({'name': f'sheetsage2.{field}', 'ok': valid,
                       'detail': value or f'Set sheetsage2.{field} to the local snapshot'})
    return checks


def weight_provenance(config, lock):
    from speech_agent.installation.provenance import snapshot_revision
    result = {}
    for field, label in (('checkpoint', 'model'), ('base_model_path', 'base')):
        root = Path(config[field]) if config.get(field) else None
        expected = lock.get(label, {}).get('revision')
        if root is not None and expected:
            revision = snapshot_revision(
                [root/'config.json', root/'model.safetensors'], expected)
            if revision:
                result[label + '_revision'] = revision
    return result
