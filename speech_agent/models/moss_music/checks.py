"""Offline source, checkpoint completeness and recorded provenance."""
import json
import math
from pathlib import Path

from .contracts import SOURCE_REVISION, MOSS_REVISION, WEIGHT_REVISION


def validate_config(config):
    if config.get('offline', True) is not True:
        raise ValueError('MOSS requires offline local serving')
    device = config.get('device', 'cuda:0')
    if not isinstance(device, str) or not device.startswith('cuda:') or not device[5:].isdigit():
        raise ValueError('MOSS device must select one explicit CUDA index')
    port = config.get('internal_port', 28007)
    if type(port) is not int or not 1 <= port <= 65535 or port == 18007:
        raise ValueError('MOSS internal_port must be a distinct valid loopback port')
    for key in ('timeout', 'startup_timeout'):
        value = config.get(key, 1800 if key == 'timeout' else 300)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'MOSS {key} must be positive and finite')


def checkpoint_files(config):
    root = Path(config['checkpoint'])
    names = ['config.json', 'tokenizer_config.json', 'preprocessor_config.json',
             'chat_template.jinja', 'configuration_moss_music.py', 'modeling_moss_music.py',
             'processing_moss_music.py', 'vocab.json', 'merges.txt', 'special_tokens_map.json',
             'added_tokens.json', 'generation_config.json', 'model.safetensors.index.json']
    index = json.loads((root/names[-1]).read_text())
    weights = index.get('weight_map')
    if not isinstance(weights, dict) or not weights:
        raise ValueError('Invalid MOSS checkpoint weight index')
    for name in set(weights.values()):
        if not isinstance(name, str) or Path(name).name != name or not name.endswith('.safetensors'):
            raise ValueError('Invalid MOSS checkpoint shard path')
        names.append(name)
    return [root/name for name in sorted(set(names))]


def asset_checks(config):
    try:
        paths = checkpoint_files(config)
        valid = all(p.is_file() and p.stat().st_size for p in paths)
        weight_provenance(config, {})
        detail = config.get('checkpoint')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        valid, detail = False, str(exc)
    return [dict(name='moss_music.checkpoint', ok=bool(valid), detail=detail)]


def weight_provenance(config, lock):
    from speech_agent.installation.provenance import snapshot_revision
    revision = snapshot_revision(checkpoint_files(config), WEIGHT_REVISION)
    return dict(checkpoint=config.get('checkpoint'), repository='OpenMOSS-Team/MOSS-Music-8B-Instruct',
        revision=revision, expected_revision=WEIGHT_REVISION,
        provenance='verified_local_snapshot' if revision else 'local_snapshot_revision_unknown',
        sglang_source_commit=SOURCE_REVISION, moss_source_commit=MOSS_REVISION)
