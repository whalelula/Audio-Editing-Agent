"""Local assets and honest provenance; no network and no weight hashing."""
from pathlib import Path

from .contracts import SOURCE_REVISION


def validate_config(config):
    if config.get('source_revision', SOURCE_REVISION) != SOURCE_REVISION:
        raise ValueError('muscriptor.source_revision must match the pinned official source')


def asset_checks(config):
    value = config.get('checkpoint')
    path = Path(value) if value else None
    valid = path is not None and path.is_file() and path.stat().st_size > 0
    return [{'name': 'muscriptor.checkpoint', 'ok': valid,
             'detail': value or 'Set muscriptor.checkpoint to the local model.safetensors'}]


def weight_provenance(config, lock):
    return {'checkpoint': config.get('checkpoint'), 'repository': 'MuScriptor/muscriptor-large',
            'revision': None, 'provenance': 'local_checkpoint_download_revision_unknown'}
