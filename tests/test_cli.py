import speech_agent.installation.runtime as runtime_checks
import speech_agent.execution.sessions as execution_sessions
from speech_agent.execution.router import ToolRouter
from speech_agent.execution import TurnContext
from contextlib import nullcontext
import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import pytest

from speech_agent.configuration.loader import load_config, load_credentials, load_settings
from speech_agent.interfaces.cli import main


def test_credentials_are_loaded_without_copying_to_config(tmp_path,monkeypatch):
    secret=tmp_path/'key';secret.write_text('test-secret-value\n')
    monkeypatch.delenv('TEST_API_KEY',raising=False)
    config={'deepseek':{'api_key_file':str(secret),'api_key_env':'TEST_API_KEY'}}
    assert load_credentials(config)['deepseek'] is True
    assert os.environ['TEST_API_KEY']=='test-secret-value'
    assert 'test-secret-value' not in json.dumps(config)


def test_environment_takes_precedence_over_key_file(tmp_path,monkeypatch):
    monkeypatch.setenv('TEST_API_KEY','existing')
    config={'deepseek':{'api_key_file':str(tmp_path/'missing'),'api_key_env':'TEST_API_KEY'}}
    assert load_credentials(config)['deepseek'] is True
    assert os.environ['TEST_API_KEY']=='existing'


def test_config_merge_retains_model_paths(tmp_path):
    path=tmp_path/'config.json';path.write_text(json.dumps({'qwen':{'remote':{'model':'replacement'}},'auk':{'checkpoint':'weights/auk_base.safetensors'}}))
    config=load_config(path)
    assert config['qwen']['remote']['model']=='replacement'
    assert config['auk']['checkpoint'].endswith('auk_base.safetensors')


def test_run_rejects_missing_credentials_before_creating_project(tmp_path,monkeypatch,capsys):
    monkeypatch.delenv('DEEPSEEK_API_KEY',raising=False)
    cfg=tmp_path/'config.json';cfg.write_text(json.dumps({'dsh':{'api_key_file':None},'deepseek':{'api_key_file':None}}))
    src=tmp_path/'a.wav';sf.write(src,np.zeros(2400),24000)
    output=tmp_path/'out'
    assert main(['--config',str(cfg),'run','--audio',str(src),'--instruction','louder','--output-dir',str(output)])==2
    assert not output.exists()
    assert 'DEEPSEEK_API_KEY' in capsys.readouterr().err


def test_render_existing_project_no_api(tmp_path,capsys):
    from speech_agent.audio import Project
    src=tmp_path/'a.wav';sf.write(src,np.ones(2400)*.1,24000,subtype='FLOAT')
    project=Project.create(tmp_path/'project',src)
    project.add_clip(project.original_sample_id)
    project.update_clip(project.clips()[0].clip_id,gain=2)
    assert main(['render','--project',str(project.root)])==0
    result=json.loads(capsys.readouterr().out)
    assert Path(result['path']).exists()
    data,_=sf.read(result['path'])
    assert abs(data.max()-.2)<1e-7




def test_cli_hides_custom_credentials_in_top_level_error(monkeypatch,capsys):
    import speech_agent.interfaces.cli as cli
    monkeypatch.setenv('CUSTOM_DEEPSEEK_TOKEN','private-custom-secret')
    monkeypatch.setattr(cli,'load_config',lambda path: {'deepseek':{'api_key_env':'CUSTOM_DEEPSEEK_TOKEN'}})
    def fail(config):raise RuntimeError('upstream private-custom-secret')
    monkeypatch.setattr(cli,'doctor',fail)
    assert cli.main(['doctor'])==2
    stderr=capsys.readouterr().err
    assert 'private-custom-secret' not in stderr
    assert '[REDACTED]' in stderr


@pytest.mark.parametrize('reference',[False,True])
def test_cli_accepts_text_only_and_voice_reference_without_audio(tmp_path,monkeypatch,reference):
    import speech_agent.interfaces.cli as cli
    captured=[]
    monkeypatch.setattr(cli,'load_config',lambda path:{})
    monkeypatch.setattr(cli,'run_task',lambda args,cfg:captured.append(args) or 0)
    args=['run','--instruction','Say hello','--output-dir',str(tmp_path/'out')]
    if reference: args+=['--reference-audio',str(tmp_path/'ref.wav')]
    assert cli.main(args)==0
    assert captured[0].audio is None
    assert bool(captured[0].reference_audio)==reference


@pytest.mark.parametrize('ending,status', [('incomplete','incomplete'), ('stop','uncertain'),
    ('error','agent_error'), ('cancel','cancelled'), ('complete','completed')])
def test_run_commits_only_explicit_completion(tmp_path, monkeypatch, capsys, ending, status):
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace
    import speech_agent.interfaces.cli as cli
    import speech_agent.execution.tools as service_module
    from speech_agent.audio import Project
    import speech_agent.dsh.profile as launch_dsh
    real_service = service_module.ToolExecutor
    worker = SimpleNamespace(close=lambda: None, cancel=lambda: None)
    monkeypatch.setattr(service_module, 'ToolExecutor',
        lambda project, config, *, context: real_service(project, config, engines=worker, perception=worker, context=context))
    for name in ('verify_runtime', 'environment_record'):
        monkeypatch.setattr(cli, name, lambda config: {})
    monkeypatch.setattr(cli, 'prepared_model_services', lambda config: nullcontext({}))
    monkeypatch.setattr(cli, 'load_credentials', lambda config: {'dsh': True})
    active = []
    @contextmanager
    def backend(service):
        active.append(service)
        yield 'http://test', 'token'
    monkeypatch.setattr(cli, 'backend', backend)
    def run(*args, **kwargs):
        kwargs['on_event']({'type':'todo/write', 'todos':[{'content':'Adjust gain', 'status':'in_progress'}]})
        backend = active[0]
        identity = dict(root_id=kwargs['root_id'], generation=1, agent_id=kwargs['root_id'])
        from functools import partial
        call = partial(backend.call, **identity)
        state = call('run_python', {'code': 'result = project.snapshot()'})['result']
        assert not state['playlist']['clips']
        call('run_python', {'code': f"project.add_clip({state['original_sample_id']!r}, gain=2)"})
        if ending == 'stop': call('workflow_stop', {'reason': 'cannot complete'})
        if ending == 'error': raise RuntimeError('connection lost')
        if ending == 'cancel': raise KeyboardInterrupt()
        if ending == 'complete':
            render = call('run_python', {'code': 'render_mix()'})
            call('workflow_finish', {'render_id': render['render_id']})
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(launch_dsh, 'run_dsh', run)
    src = tmp_path/'input.wav'
    sf.write(src, np.ones(2400)*.1, 24000, subtype='FLOAT')
    args = SimpleNamespace(output_dir=tmp_path/'out', audio=src, instruction='louder')
    config = load_settings(required_engines=())
    config['model_services'] = {'enabled': []}
    result = cli.run_task(args, config)
    assert result == (0 if ending == 'complete' else 2)
    project = Project(args.output_dir)
    if ending == 'complete':
        assert project.clips()[0].gain == 2
    else:
        assert not project.clips()
    assert not TurnContext.index(project.root).get('active_turn')
    captured = capsys.readouterr()
    assert '[计划]' in captured.err and 'Adjust gain' in captured.err
    report = json.loads(captured.out)
    assert report['status'] == status
    assert report['committed'] is (ending == 'complete')
    assert json.loads((args.output_dir/'report.json').read_text()) == report


@pytest.mark.parametrize('entry', ['run', 'chat'])
def test_main_agent_preflight_uses_dsh_credentials_independently_of_pe(tmp_path, monkeypatch, entry):
    from types import SimpleNamespace
    import speech_agent.interfaces.cli as cli
    import speech_agent.interfaces.chat as chat
    monkeypatch.setenv('MAIN_AGENT_KEY', 'main-only-fixture')
    monkeypatch.delenv('PE_ONLY_KEY', raising=False)
    config = {'dsh': {'api_key_env': 'MAIN_AGENT_KEY'},
              'deepseek': {'api_key_env': 'PE_ONLY_KEY'}}
    def reached_runtime(_config):
        raise RuntimeError('runtime boundary reached')
    target = cli if entry == 'run' else runtime_checks
    monkeypatch.setattr(target, 'task_runtime_config', lambda value: value)
    monkeypatch.setattr(target, 'verify_runtime', reached_runtime)
    with pytest.raises(RuntimeError, match='runtime boundary reached'):
        if entry == 'run':
            cli.run_task(SimpleNamespace(output_dir=tmp_path / 'out'), config)
        else:
            execution_sessions.preflight(config)
    assert not (tmp_path / 'out').exists()


def test_environment_record_keeps_official_release_identity_without_a_git_checkout(monkeypatch):
    from types import SimpleNamespace
    import speech_agent.interfaces.cli as cli
    facts = {'source_dir': '/published/packages/dsh', 'version': '0.2.0-rc.2',
             'revision': '639ed015397290b3745d163aafe02ffee4aa3f84',
             'package_name': '@deepseek-ai/dsh', 'cli_path': '/published/cli.js'}
    monkeypatch.setattr(runtime_checks, 'python_environment', lambda config: {})
    monkeypatch.setattr(runtime_checks, 'enabled_engines', lambda config: [])
    monkeypatch.setattr(runtime_checks.importlib.metadata, 'version', lambda name: 'fixture-version')
    def command(args, **kwargs):
        assert args[0] == '/fixture/ffmpeg'
        return SimpleNamespace(returncode=0, stdout='ffmpeg fixture\n')
    monkeypatch.setattr(runtime_checks.subprocess, 'run', command)
    record = runtime_checks.environment_record({'_installation': {'dsh': facts},
                                     'qwen': {}, 'dsp': {'ffmpeg_path': '/fixture/ffmpeg'}})
    assert record['dsh'] == facts
