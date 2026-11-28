"""Versions are checked against actual local sources and download records."""
import json
import subprocess
from pathlib import Path
import pytest
from speech_agent.installation import provenance


def snapshot(tmp_path, relative, revision):
    file = tmp_path/relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b'weight')
    metadata = tmp_path/'.cache/huggingface/download'/(relative+'.metadata')
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(revision+'\netag\n0\n')
    return file


def test_missing_weight_metadata_does_not_claim_config_revision(tmp_path):
    file = tmp_path/'model'; file.write_text('weight')
    assert provenance.snapshot_revision([file], 'locked') is None
    assert provenance.model_provenance('stable_audio', {'revision': 'invented'}) == {}
    assert provenance.model_provenance('ace_step', {'source_commit': 'invented'}) == {}


def test_weight_provenance_checks_real_symlink_target_and_rejects_conflict(tmp_path):
    file = snapshot(tmp_path/'original', 'model', 'locked')
    link = tmp_path/'private'; link.symlink_to(file)
    assert provenance.snapshot_revision([link], 'locked') == 'locked'
    with pytest.raises(ValueError, match='revision differs'):
        provenance.snapshot_revision([link], 'other')


def test_source_provenance_rejects_dirty_or_wrong_checkout(tmp_path, monkeypatch):
    repo = tmp_path/'source'; repo.mkdir()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    git('init', '-q'); git('config', 'user.email', 'test@example.test'); git('config', 'user.name', 'Test')
    (repo/'module').write_text('original')
    git('add', '.'); git('commit', '-qm', 'source')
    commit = git('rev-parse', 'HEAD')
    monkeypatch.setattr(provenance, 'sources_lock', lambda: {'sources': {'sam': {'commit': commit}}})
    assert provenance.model_provenance('sam', {'repo': str(repo)}) == {'source_commit': commit}
    (repo/'module').write_text('modified')
    with pytest.raises(RuntimeError, match='modified'):
        provenance.model_provenance('sam', {'repo': str(repo)})


def test_ace_output_uses_verified_weight_files(tmp_path):
    from speech_agent.installation.checks import sources_lock
    lock = sources_lock()['weights']['ace_step']
    base = tmp_path/'base'
    common = tmp_path/'common'
    for file in ('config.json', 'model.safetensors', 'silence_latent.pt'):
        snapshot(base, file, lock['base']['revision'])
    result = provenance.model_provenance('ace_step', {'base_dir': str(base), 'common_dir': str(common), 'model_revision': 'invented'})
    assert result['model_revision'] == lock['base']['revision']
    assert 'common_revision' not in result


def test_stable_revision_requires_config_checkpoint_and_encoder(tmp_path):
    from speech_agent.installation.checks import sources_lock
    revision = sources_lock()['weights']['stable_audio']['revision']
    checkpoint = snapshot(tmp_path, 'model.safetensors', revision)
    config = snapshot(tmp_path, 'config.json', revision)
    snapshot(tmp_path, 'text/model.safetensors', revision)
    cfg = dict(checkpoint=str(checkpoint), config=str(config), t5_path=str(tmp_path/'text'))
    assert provenance.model_provenance('stable_audio', cfg)['revision'] == revision
    (tmp_path/'text/new-unverified-file').write_text('weight')
    assert provenance.model_provenance('stable_audio', cfg) == {}
