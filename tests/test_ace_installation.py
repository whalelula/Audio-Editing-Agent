"""ACE uses a pinned runtime without mutating shared checkpoints or environments."""
import json
from pathlib import Path
import sys
import pytest
from speech_agent.configuration.loader import _read_layer, validate_settings
from speech_agent.installation import read_installation
from test_conda_environment import installed_launcher
import speech_agent.installation.executor as install
from speech_agent.models.ace_step.checkpoints import prepare_ace_checkpoints
from speech_agent.installation.checks import check_ace_snapshot


def test_installation_allows_uninstalled_ace(tmp_path):
    root, runtime, _, _ = installed_launcher(tmp_path)
    facts = json.loads((runtime / 'installation.json').read_text())
    facts['engines'].pop('ace_step', None)
    (runtime / 'installation.json').write_text(json.dumps(facts))
    assert 'ace_step' not in read_installation(runtime, root)['engines']


def test_source_directories_resolve_relative_to_config(tmp_path):
    config = tmp_path / 'local.json'
    config.write_text(json.dumps({'ace_step': {'base_dir': '../base', 'common_dir': '../common'}}))
    assert _read_layer(config)['ace_step']['base_dir'] == str(tmp_path.parent / 'base')
    assert _read_layer(config)['ace_step']['common_dir'] == str(tmp_path.parent / 'common')


@pytest.mark.parametrize('enabled', [['unknown'], ['sam', 'sam'], 'sam', [1]])
def test_enabled_services_reject_invalid_selection(enabled):
    with pytest.raises(ValueError, match='model_services.enabled'):
        validate_settings({'model_services': {'enabled': enabled}})


def fixture_weights(tmp_path):
    source = tmp_path / 'source/acestep/models/base'
    source.mkdir(parents=True)
    (source / 'modeling_acestep_v15_base.py').write_text('PINNED = True\n')
    base = tmp_path / 'base'; base.mkdir()
    (base / 'config.json').write_text('{}')
    (base / 'model.safetensors').write_bytes(b'weights')
    (base / 'silence_latent.pt').write_bytes(b'latent')
    (base / 'modeling_acestep_v15_base.py').write_text('OLD = True\n')
    common = tmp_path / 'common'
    for name in ['vae', 'Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B']:
        (common / name).mkdir(parents=True)
        (common / name / 'config.json').write_text('{}')
        (common / name / ('diffusion_pytorch_model.safetensors' if name == 'vae' else 'model.safetensors')).write_bytes(b'weights')
        if name != 'vae':
            (common / name / 'tokenizer.json').write_text('{}')
            (common / name / 'tokenizer_config.json').write_text('{}')
    return source.parents[2], base, common


def test_private_checkpoints_link_weights_and_use_pinned_source(tmp_path):
    source, base, common = fixture_weights(tmp_path)
    target = tmp_path / 'runtime/checkpoints'
    prepare_ace_checkpoints(target, source, base, common)
    assert (target / 'acestep-v15-base/model.safetensors').is_symlink()
    assert (target / 'acestep-v15-base/modeling_acestep_v15_base.py').read_text() == 'PINNED = True\n'
    assert not (target / 'acestep-v15-base/config.json').is_symlink()
    assert (target / 'vae').resolve() == common / 'vae'
    assert (base / 'modeling_acestep_v15_base.py').read_text() == 'OLD = True\n'
    prepare_ace_checkpoints(target, source, base, common)


def test_private_checkpoint_creation_refuses_existing_content(tmp_path):
    source, base, common = fixture_weights(tmp_path)
    target = tmp_path / 'runtime/checkpoints'; target.mkdir(parents=True)
    (target / 'unrelated.txt').write_text('keep')
    with pytest.raises(RuntimeError, match='preserved'):
        prepare_ace_checkpoints(target, source, base, common)
    assert (target / 'unrelated.txt').read_text() == 'keep'


def test_incremental_install_keeps_other_engine_records(tmp_path, monkeypatch):
    from test_installation_authority import fake_install
    installer, root, selected = fake_install(tmp_path, monkeypatch)
    runtime = tmp_path / 'runtime'
    installer.main(['--runtime', str(runtime)])
    before = json.loads((runtime / 'installation.json').read_text())
    selected.clear()
    installer.main(['--models', 'ace_step'])
    after = json.loads((runtime / 'installation.json').read_text())
    assert selected == [Path(before['env_root']) / 'speech-editing-agent', Path(before['env_root']) / 'speech-editing-agent-ace_step']
    for name in ['auk','sam','stable_audio']:
        assert after['engines'][name] == before['engines'][name]
    assert after['main_python'] == before['main_python']


def test_disabled_engines_do_not_require_assets_or_dependencies():
    from speech_agent.installation.preflight import asset_checks, engine_checks
    config = {'model_services': {'enabled': []}}
    assert asset_checks(config) == []
    assert engine_checks(config) == []


def test_snapshot_validation_rejects_wrong_revision_without_changing_files(tmp_path):
    checkpoint = tmp_path / 'model.safetensors'; checkpoint.write_bytes(b'weights')
    metadata = tmp_path / '.cache/huggingface/download/model.safetensors.metadata'
    metadata.parent.mkdir(parents=True)
    metadata.write_text('wrong-revision\ncontent-id\n0\n')
    with pytest.raises(RuntimeError, match='revision'):
        check_ace_snapshot(tmp_path, {'revision': 'pinned-revision'}, ['model.safetensors'])
    assert checkpoint.read_bytes() == b'weights'
    metadata.write_text('pinned-revision\ncontent-id\n0\n')
    check_ace_snapshot(tmp_path, {'revision': 'pinned-revision'}, ['model.safetensors'])


def test_snapshot_validation_requires_every_expected_file(tmp_path):
    with pytest.raises(RuntimeError, match='Missing'):
        check_ace_snapshot(tmp_path, {'revision': 'pinned'}, ['model.safetensors'])


def test_installation_rejects_relative_ace_checkpoint_root(tmp_path):
    root, runtime, _, _ = installed_launcher(tmp_path)
    facts = json.loads((runtime / 'installation.json').read_text())
    facts['engines']['ace_step']['checkpoint_root'] = '../weights'
    (runtime / 'installation.json').write_text(json.dumps(facts))
    with pytest.raises(ValueError, match='absolute'):
        read_installation(runtime, root)


def test_revalidation_keeps_prepared_checkpoint_record(tmp_path, monkeypatch):
    from test_installation_authority import fake_install
    installer, root, _ = fake_install(tmp_path, monkeypatch)
    runtime = tmp_path / 'runtime'
    installer.main(['--runtime', str(runtime)])
    record = runtime / 'installation.json'
    facts = json.loads(record.read_text())
    facts['engines']['ace_step']['checkpoint_root'] = str(runtime / 'ace_step/checkpoints')
    facts['engines']['ace_step']['weights'] = install.sources_lock()['weights']['ace_step']
    record.write_text(json.dumps(facts))
    installer.main(['--models', 'ace_step'])
    after = json.loads(record.read_text())
    assert after['engines']['ace_step'] == facts['engines']['ace_step']
