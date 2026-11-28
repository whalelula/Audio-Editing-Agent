"""Stable Audio required local assets."""
from ..assets import check_assets


def asset_checks(config):
    return check_assets('stable_audio', config, ('config', 'checkpoint', 't5_path', 'pe_config'))


def weight_provenance(cfg, lock):
    from pathlib import Path
    from speech_agent.installation.provenance import snapshot_revision
    paths = [cfg.get('checkpoint'), cfg.get('config')]
    text = Path(cfg['t5_path']) if cfg.get('t5_path') else None
    if any(not path for path in paths) or text is None or not text.is_dir():
        return {}
    paths.extend(path for path in text.rglob('*') if path.is_file() and '.cache' not in path.parts)
    revision = snapshot_revision(paths, lock['revision'])
    return {'revision': revision} if revision else {}
