"""ACE checkpoint validation without importing model libraries."""
from pathlib import Path


def asset_checks(cfg):
    checks = []
    def check(name, ok, detail):
        checks.append({'name': name, 'ok': bool(ok), 'detail': str(detail)})
    try:
        from speech_agent.models.ace_step.checkpoints import validate_sources
        validate_sources(cfg)
        check('ace_step.checkpoints',True,f"{cfg['base_dir']}; {cfg['common_dir']}")
    except (ValueError,OSError,ImportError) as exc:
        check('ace_step.checkpoints',False,exc)
    value=cfg.get('pe_config')
    check('ace_step.pe_config',bool(value and Path(value).is_file()),value or 'Set ace_step.pe_config')
    return checks


def weight_provenance(cfg, lock):
    from speech_agent.installation.provenance import snapshot_revision
    if not cfg.get('base_dir') or not cfg.get('common_dir'):
        return {}
    base, common_root = Path(cfg['base_dir']), Path(cfg['common_dir'])
    result = {}
    def weights(folder):
        indexes = list(folder.glob('*.safetensors.index.json'))
        if not indexes:
            return [p for p in (folder/'model.safetensors', folder/'diffusion_pytorch_model.safetensors') if p.is_file()] or [folder/'model.safetensors']
        import json
        files = list(indexes)
        for index in indexes:
            try:
                shards = json.loads(index.read_text())['weight_map'].values()
                for name in shards:
                    if not isinstance(name, str) or Path(name).name != name:
                        raise ValueError('Invalid ACE-Step weight shard')
                    files.append(folder/name)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f'Invalid ACE-Step weight index: {index}') from exc
        return files
    revision = snapshot_revision([base/'config.json', base/'silence_latent.pt', *weights(base)], lock['base']['revision'])
    if revision:
        result['model_revision'] = revision
    common = []
    for component in ('vae', 'Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B'):
        folder = common_root/component
        common.extend([folder/'config.json', *weights(folder)])
        if component != 'vae':
            common.extend(folder/name for name in ('tokenizer.json', 'tokenizer_config.json'))
    revision = snapshot_revision(common, lock['common']['revision'])
    if revision:
        result['common_revision'] = revision
    return result
