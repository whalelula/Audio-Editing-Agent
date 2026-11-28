"""Read-only ACE snapshot validation and private, installation-owned layouts."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import tempfile

COMPONENTS = ('vae', 'Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B')


def _require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'Missing or empty ACE-Step asset: {path}')


def _validate_components(components):
    for name, folder in components.items():
        _require_file(folder / 'config.json')
        try:
            model_config = json.loads((folder / 'config.json').read_text())
        except (ValueError, UnicodeError):
            raise ValueError(f'Invalid ACE-Step model configuration: {folder}') from None
        if not isinstance(model_config, dict):
            raise ValueError(f'Invalid ACE-Step model configuration: {folder}')
        indexes = list(folder.glob('*.safetensors.index.json'))
        if indexes:
            for index in indexes:
                try:
                    shards = set(json.loads(index.read_text())['weight_map'].values())
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise ValueError(f'Invalid ACE-Step weight index: {index}') from None
                if not shards:
                    raise ValueError(f'Empty ACE-Step weight index: {index}')
                for shard in shards:
                    if not isinstance(shard, str) or Path(shard).name != shard:
                        raise ValueError(f'Invalid ACE-Step weight shard in {index}')
                    _require_file(folder / shard)
        else:
            weights = [folder / 'model.safetensors', folder / 'diffusion_pytorch_model.safetensors']
            if not any(path.is_file() and path.stat().st_size for path in weights):
                raise ValueError(f'Missing ACE-Step safetensors weights: {folder}')
        if name in ('Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B'):
            for filename in ('tokenizer.json', 'tokenizer_config.json'):
                _require_file(folder / filename)
    _require_file(components['acestep-v15-base'] / 'silence_latent.pt')


def source_components(config):
    for key in ('base_dir', 'common_dir'):
        if not config.get(key):
            raise ValueError(f'Set ace_step.{key} in config/local.json')
    return {'acestep-v15-base': Path(config['base_dir']),
            **{name: Path(config['common_dir']) / name for name in COMPONENTS}}


def _validate_selection(config):
    if config.get('model', 'acestep-v15-base') != 'acestep-v15-base' or config.get('lm_model', 'acestep-5Hz-lm-1.7B') != 'acestep-5Hz-lm-1.7B':
        raise ValueError('ACE-Step integration requires base DiT and 1.7B LM')


def validate_sources(config):
    """Inspect downloaded snapshots without creating directories or importing Torch."""
    _validate_selection(config)
    _validate_components(source_components(config))


def validate_checkpoints(config):
    _validate_selection(config)
    root = Path(config['checkpoint_root'])
    _validate_components({name: root / name for name in ('acestep-v15-base', *COMPONENTS)})
    base = root / 'acestep-v15-base'
    if base.is_symlink() or any(p.is_symlink() for p in base.iterdir() if p.suffix in ('.json', '.py')):
        raise ValueError('ACE-Step base model code/config must be private copies, not shared symlinks')


def prepare_ace_checkpoints(target, repo, base, common):
    """Copy mutable small files and link shared weights; never overwrite an existing view."""
    target, repo, base, common = map(Path, (target, repo, base, common))
    identity = {'source': str(repo.resolve()), 'base': str(base.resolve()), 'common': str(common.resolve())}
    marker = target / '.speech-agent-checkpoints.json'
    existing = target.exists() or target.is_symlink()
    if existing:
        try:
            matches = not target.is_symlink() and json.loads(marker.read_text()) == identity
        except (OSError, ValueError):
            matches = False
        if not matches:
            raise RuntimeError(f'Existing checkpoint directory preserved: {target}; choose a new runtime directory')
    validate_sources({'base_dir': str(base), 'common_dir': str(common)})
    code = sorted(p for p in (repo / 'acestep/models/base').glob('*.py') if p.name != '__init__.py')
    if not code:
        raise ValueError(f'Missing pinned ACE-Step model source: {repo / "acestep/models/base"}')
    for item in code:
        _require_file(item)
    base_files = sorted(item for item in base.iterdir()
                        if item.is_file() and not item.name.startswith('.') and item.suffix != '.py')
    if existing:
        links = [(target/'acestep-v15-base'/item.name, item)
                 for item in base_files if item.suffix != '.json']
        links.extend((target/name, common/name) for name in COMPONENTS)
        for link, source in links:
            if not link.is_symlink() or link.resolve() != source.resolve():
                raise RuntimeError(f'Existing checkpoint directory preserved: {target}; '
                                   f'ACE-Step link source differs: {link}; choose a new runtime directory')
        validate_checkpoints({'checkpoint_root': str(target)})
        for item in code:
            _require_file(target / 'acestep-v15-base' / item.name)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ace-checkpoints-', dir=target.parent) as temporary:
        stage = Path(temporary) / 'checkpoints'
        dit = stage / 'acestep-v15-base'
        dit.mkdir(parents=True)
        for item in base_files:
            if item.suffix == '.json':
                shutil.copy2(item, dit / item.name)
            else:
                (dit / item.name).symlink_to(item.resolve())
        for item in code:
            shutil.copy2(item, dit / item.name)
        for name in COMPONENTS:
            (stage / name).symlink_to((common / name).resolve(), target_is_directory=True)
        (stage / marker.name).write_text(json.dumps(identity, indent=2) + '\n')
        validate_checkpoints({'checkpoint_root': str(stage)})
        stage.rename(target)
    return target
