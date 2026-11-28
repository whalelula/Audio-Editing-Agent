"""Cloud-only Git trust still verifies the locked commit and tracked files."""
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from deployment.services import model_service
from speech_agent.installation.checks import check_checkout


@pytest.fixture
def checkout(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / 'config'),
               GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=str(tmp_path / 'global'),
               GIT_OPTIONAL_LOCKS='0')
    with patch.dict(os.environ, env, clear=True):
        repo = tmp_path / 'image-source'
        subprocess.run(['git', 'init', '-q', str(repo)], check=True)
        (repo / 'tracked.txt').write_text('original\n')
        subprocess.run(['git', '-C', str(repo), 'add', 'tracked.txt'], check=True)
        subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Test',
                        '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], check=True)
        commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        os.environ['GIT_TEST_ASSUME_DIFFERENT_OWNER'] = '1'
        yield repo, {'commit': commit}


def test_exact_image_checkout_is_trusted(checkout):
    repo, spec = checkout
    with pytest.raises(subprocess.CalledProcessError):
        check_checkout(repo, spec)
    model_service.trust_image_checkout(repo)
    check_checkout(repo, spec)


def test_another_checkout_still_rejected(checkout):
    repo, spec = checkout
    model_service.trust_image_checkout(repo.parent / 'different-source')
    with pytest.raises(subprocess.CalledProcessError):
        check_checkout(repo, spec)


def test_wrong_commit_still_rejected(checkout):
    repo, _ = checkout
    model_service.trust_image_checkout(repo)
    with pytest.raises(RuntimeError, match='Wrong source commit'):
        check_checkout(repo, {'commit': '0' * 40})


def test_tracked_modification_still_rejected(checkout):
    repo, spec = checkout
    model_service.trust_image_checkout(repo)
    (repo / 'tracked.txt').write_text('modified\n')
    with pytest.raises(RuntimeError, match='modified tracked files'):
        check_checkout(repo, spec)


def test_existing_process_git_settings_are_preserved(checkout):
    repo, spec = checkout
    os.environ.update(GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='core.abbrev', GIT_CONFIG_VALUE_0='12')
    model_service.trust_image_checkout(repo)
    check_checkout(repo, spec)
    actual = subprocess.check_output(['git', '-C', str(repo), 'config', '--get', 'core.abbrev'], text=True)
    assert actual.strip() == '12'
    assert os.environ['GIT_CONFIG_COUNT'] == '2'
    assert not Path(os.environ['GIT_CONFIG_GLOBAL']).exists()


def test_ordinary_source_check_does_not_trust_foreign_checkout(checkout):
    repo, spec = checkout
    with pytest.raises(subprocess.CalledProcessError):
        check_checkout(repo, spec)
    assert 'GIT_CONFIG_COUNT' not in os.environ


def test_cloud_entry_trusts_installation_record_before_startup(checkout, tmp_path, monkeypatch):
    repo, spec = checkout
    record = tmp_path / 'image-installation.json'
    record.write_text(json.dumps({'environments': {'sam': {'repo': str(repo)}}}))
    config = tmp_path / 'cloud.json'
    config.write_text(json.dumps({'environment_record': str(record), 'project_settings': {},
                                 'persistent_root': str(tmp_path / 'persistent'),
                                 'deployment_id': 'fixture', 'code_snapshot_id': 'fixture'}))
    monkeypatch.setattr(sys, 'argv', ['model_service', '--config', str(config), '--engine', 'sam',
                                    '--node-root', str(tmp_path / 'node')])
    class StopBeforeModels(Exception):
        pass
    def stop_before_models(*args, **kwargs):
        check_checkout(repo, spec)
        raise StopBeforeModels
    from speech_agent.models import lifecycle
    monkeypatch.setattr(lifecycle, 'private_json', stop_before_models)
    with pytest.raises(StopBeforeModels):
        model_service.main()
