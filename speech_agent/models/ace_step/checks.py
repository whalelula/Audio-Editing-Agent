"""ACE checkpoint validation without importing model libraries."""
from pathlib import Path


def asset_checks(cfg):
    checks = []
    def check(name, ok, detail):
        checks.append({'name': name, 'ok': bool(ok), 'detail': str(detail)})
    try:
        from speech_agent.models.ace_step.runtime import validate_checkpoints
        if not cfg.get('checkpoint_root'):
            raise ValueError('Set ace_step.checkpoint_root in config/local.json')
        validate_checkpoints(cfg)
        check('ace_step.checkpoints',True,cfg.get('checkpoint_root'))
    except (ValueError,OSError,ImportError) as exc:
        check('ace_step.checkpoints',False,exc)
    value=cfg.get('pe_config')
    check('ace_step.pe_config',bool(value and Path(value).is_file()),value or 'Set ace_step.pe_config')
    return checks


def weight_provenance(cfg, lock):
    from speech_agent.installation.provenance import snapshot_revision
    if not cfg.get('checkpoint_root'):
        return {}
    root = Path(cfg['checkpoint_root'])
    base = root/cfg.get('model', 'acestep-v15-base')
    result = {}
    revision = snapshot_revision([base/'model.safetensors', base/'silence_latent.pt'], lock['base']['revision'])
    if revision:
        result['model_revision'] = revision
    common = [root/'vae/diffusion_pytorch_model.safetensors']
    for component in ('Qwen3-Embedding-0.6B', cfg.get('lm_model', 'acestep-5Hz-lm-1.7B')):
        common.extend(root/component/name for name in ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json'))
    revision = snapshot_revision(common, lock['common']['revision'])
    if revision:
        result['common_revision'] = revision
    return result
