"""Record only revisions supported by locked sources and local download metadata."""
from pathlib import Path
from .checks import check_checkout, sources_lock
from speech_agent.models.registry import get_model, implementation


def snapshot_revision(paths, expected):
    """Missing provenance stays unknown; conflicting metadata is an explicit error."""
    verified = True
    for filename in paths:
        path = Path(filename).resolve()
        metadata = None
        for root in path.parents:
            candidate = root/'.cache/huggingface/download'/(str(path.relative_to(root))+'.metadata')
            if candidate.is_file():
                metadata = candidate
                break
        if not path.is_file() or not path.stat().st_size or metadata is None:
            verified = False
            continue
        rows = metadata.read_text().splitlines()
        if not rows or rows[0] != expected:
            raise ValueError(f'Checkpoint revision differs from dependency lock: {path}')
    return expected if verified and paths else None


def model_provenance(name, config):
    spec = get_model(name)
    lock = sources_lock()
    result = {}
    if config.get('repo'):
        source = lock['sources'][spec.installation.source]
        check_checkout(config['repo'], source)
        result['source_commit'] = source['commit']
    if spec.provenance:
        result.update(implementation(spec.provenance)(config, lock.get('weights', {}).get(spec.installation.source, {})))
    return result
