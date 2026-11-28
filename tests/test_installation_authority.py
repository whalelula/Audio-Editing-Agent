"""An installation, not old user paths, selects executable code and tools."""
import speech_agent.installation.runtime as runtime_checks
import json
from pathlib import Path
import pytest
import speech_agent.configuration.loader as config


def project(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    (root / 'config').mkdir(parents=True)
    (root / 'config/default.json').write_text(json.dumps({
        'auk': {}, 'sam': {}, 'dsh': {}, 'dsp': {},
        'deepseek': {'model': 'deepseek-chat'}, 'qwen': {},
        'loop': json.loads((config.V1/'config/default.json').read_text())['loop']}))
    monkeypatch.setattr(config, 'V1', root)
    return root


@pytest.mark.parametrize('section,field', [
    ('auk', 'repo'), ('sam', 'repo'), ('dsh', 'source_dir'),
    ('dsh', 'node_path'), ('dsp', 'ffmpeg_path'),
    ('deepseek', 'api_key'), ('qwen', 'api_key'),
])
def test_old_fields_are_rejected_before_installation_lookup(tmp_path, monkeypatch, section, field):
    root = project(tmp_path, monkeypatch)
    (root / 'config/local.json').write_text(json.dumps({section: {field: '/old/value'}}))
    with pytest.raises(ValueError, match=section + r'\.' + field):
        config.load_config()


@pytest.mark.parametrize('name', ['SPEECH_AGENT_ENV_ROOT', 'SPEECH_AGENT_NODE'])
def test_old_environment_overrides_are_rejected(tmp_path, monkeypatch, name):
    project(tmp_path, monkeypatch)
    monkeypatch.setenv(name, '/old/value')
    with pytest.raises(ValueError, match=name):
        config.load_config()


def test_missing_installation_does_not_guess_tools(tmp_path, monkeypatch):
    project(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='setup_env.sh'):
        config.load_config()


def test_environment_root_reuses_successful_custom_installation(tmp_path):
    from speech_agent.installation import select_env_root
    runtime = tmp_path / 'runtime'; runtime.mkdir()
    root = tmp_path / 'project'
    custom = tmp_path / 'custom-envs'
    (runtime / 'installation.json').write_text(json.dumps({'project_root': str(root), 'env_root': str(custom)}))
    assert select_env_root(None, runtime, root, tmp_path / 'conda') == custom
    assert select_env_root(tmp_path / 'new', runtime, root, tmp_path / 'conda') == tmp_path / 'new'


def test_moved_project_does_not_reuse_old_environment_root(tmp_path):
    from speech_agent.installation import select_env_root
    runtime = tmp_path / 'runtime'; runtime.mkdir()
    (runtime / 'installation.json').write_text(json.dumps({'project_root': '/old/project', 'env_root': '/old/envs'}))
    assert select_env_root(None, runtime, tmp_path / 'new-project', tmp_path / 'conda') == tmp_path / 'conda/envs'


def fake_install(tmp_path, monkeypatch):
    import sys
    import speech_agent.installation.executor as install
    import speech_agent.installation.dsh as bootstrap_dsh
    root = project(tmp_path, monkeypatch)
    lock = json.loads((Path(__file__).resolve().parents[1] / 'dependencies/sources.lock.json').read_text())
    (root/'dependencies').mkdir()
    (root/'dependencies/sources.lock.json').write_text(json.dumps(lock))
    monkeypatch.setattr(install, 'V1', root)
    monkeypatch.setattr(install, 'platform_check', lambda: None)
    monkeypatch.setenv('CONDA_EXE', '/fake/conda')
    monkeypatch.setattr(install, 'output', lambda args: str(tmp_path/'conda'))
    selected = []
    def environment(conda, prefix, *args, **kwargs):
        selected.append(Path(prefix))
        return str(Path(prefix)/'bin/python')
    monkeypatch.setattr(install, 'ensure_environment', environment)
    monkeypatch.setattr(install, 'checkout', lambda spec, runtime, name: runtime/'sources'/f'{name}-{spec["commit"]}')
    monkeypatch.setattr(install, 'install_tools', lambda conda, env_root, runtime, lock: {'node_path': str(env_root/'tools/bin/node'), 'ffmpeg_path': str(runtime/'tools/ffmpeg')})
    monkeypatch.setattr(bootstrap_dsh, 'bootstrap', lambda runtime, node: {'source_dir': str(runtime/'packages'/f'dsh-{lock["sources"]["dsh"]["version"]}'), 'cli_path': str(runtime/'packages'/f'dsh-{lock["sources"]["dsh"]["version"]}'/'node_modules/@deepseek-ai/dsh/lib/bin.js'), 'package_name': '@deepseek-ai/dsh', 'version': lock['sources']['dsh']['version'], 'revision': lock['sources']['dsh']['commit'], 'node_path': str(node)})
    return install, root, selected


def test_reinstall_without_flags_keeps_custom_environment_and_runtime(tmp_path, monkeypatch):
    install, root, selected = fake_install(tmp_path, monkeypatch)
    runtime = tmp_path/'custom-runtime'; envs = tmp_path/'custom-envs'
    install.main(['--runtime', str(runtime), '--env-root', str(envs)])
    selected.clear()
    install.main([])
    assert selected[0] == envs/'speech-editing-agent'
    assert config.load_config()['_installation']['env_root'] == str(envs)
    assert (root/'.runtime/runtime-path').read_text().strip() == str(runtime)


def test_failed_environment_switch_preserves_successful_installation(tmp_path, monkeypatch):
    install, root, _ = fake_install(tmp_path, monkeypatch)
    runtime = tmp_path/'runtime'
    install.main(['--runtime', str(runtime), '--env-root', str(tmp_path/'original')])
    before = (runtime/'installation.json').read_bytes()
    pointer = (root/'.runtime/runtime-path').read_bytes()
    def fail(*args, **kwargs):
        raise RuntimeError('incomplete new install')
    monkeypatch.setattr(install, 'ensure_environment', fail)
    with pytest.raises(RuntimeError, match='incomplete'):
        install.main(['--env-root', str(tmp_path/'new')])
    assert (runtime/'installation.json').read_bytes() == before
    assert (root/'.runtime/runtime-path').read_bytes() == pointer


def test_python_reuse_changes_require_installation(tmp_path, monkeypatch):
    install, root, _ = fake_install(tmp_path, monkeypatch)
    install.main([])
    (root/'config/local.json').write_text(json.dumps({'auk': {'python': '/changed/bin/python'}}))
    with pytest.raises(ValueError, match=r'auk\.python changed'):
        config.load_config()


def test_invalid_runtime_rejected_before_output_creation(tmp_path, monkeypatch):
    from argparse import Namespace
    import speech_agent.interfaces.cli as cli
    output=tmp_path/'result'
    monkeypatch.setattr(cli,'load_credentials',lambda config: {'deepseek':True,'qwen':True})
    args=Namespace(audio=tmp_path/'absent.wav',output_dir=output,instruction='edit')
    with pytest.raises((ValueError,RuntimeError),match='installation'):
        settings = config.load_settings(required_engines=())
        settings['model_services'] = {'enabled': []}
        cli.run_task(args, settings)
    assert not output.exists()


def test_explicit_runtime_can_repair_a_broken_pointer(tmp_path):
    from speech_agent.installation import select_runtime
    (tmp_path/'.runtime').mkdir()
    (tmp_path/'.runtime/runtime-path').write_text('')
    assert select_runtime(tmp_path/'recovered',{},tmp_path)==tmp_path/'recovered'


@pytest.mark.parametrize('change', ['moved','missing_dsh','wrong_source','conflicting_node'])
def test_invalid_installation_record_is_not_used(tmp_path, monkeypatch, change):
    install, root, _ = fake_install(tmp_path, monkeypatch)
    install.main([])
    path=root/'.runtime/installation.json'
    facts=json.loads(path.read_text())
    if change=='moved':facts['project_root']='/old/project'
    if change=='missing_dsh':facts.pop('dsh')
    if change=='wrong_source':facts['engines']['auk']['repo']='/old/AuK'
    if change=='conflicting_node':facts['dsh']['node_path']='/other/node'
    path.write_text(json.dumps(facts))
    with pytest.raises(ValueError,match='setup_env.sh'):
        config.load_config()


def test_bad_source_version_stops_before_output_or_api(tmp_path,monkeypatch):
    from argparse import Namespace
    import speech_agent.interfaces.cli as cli
    import speech_agent.installation.checks as install_runtime
    install,root,_=fake_install(tmp_path,monkeypatch)
    install.main([])
    cfg=config.load_config()
    monkeypatch.setattr(cli,'load_credentials',lambda cfg:{'deepseek':True,'qwen':True})
    monkeypatch.setattr(runtime_checks,'python_environment',lambda cfg:{'ok':True})
    def bad_source(*args):raise RuntimeError('Wrong source commit')
    monkeypatch.setattr(install_runtime,'check_checkout',bad_source)
    args=Namespace(audio=tmp_path/'absent.wav',output_dir=tmp_path/'result',instruction='edit')
    with pytest.raises(RuntimeError,match='Wrong source commit'):
        cli.run_task(args,cfg)
    assert not args.output_dir.exists()
