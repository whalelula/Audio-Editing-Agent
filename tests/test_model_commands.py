import speech_agent.installation.runtime as runtime_checks
import json
import os
import socket
from pathlib import Path

import pytest
from speech_agent.configuration.loader import load_settings


def test_models_cli_dispatches_without_qwen_or_agent(monkeypatch, capsys):
    import speech_agent.interfaces.cli as cli
    from speech_agent.models import lifecycle as model_commands
    called=[]
    monkeypatch.setattr(cli, 'load_config', lambda _: {})
    monkeypatch.setattr(model_commands, 'models_command',
                        lambda cfg,action,engine: called.append((action,engine)) or {'ok':True})
    assert cli.main(['models','status','--engine','sam']) == 0
    assert called == [('status','sam')]
    assert json.loads(capsys.readouterr().out)['ok']


def test_explicit_start_checks_disabled_model_paths_before_starting(tmp_path, monkeypatch):
    from speech_agent.models import lifecycle as m
    monkeypatch.delenv('UNSET_EXPLICIT_MODEL', raising=False)
    cfg = {'model_services': {'enabled': [], 'state_dir': str(tmp_path)},
           'sam': {'checkpoint': '${UNSET_EXPLICIT_MODEL}/weights'}}
    started = []
    monkeypatch.setattr(m, 'start_service', lambda *args: started.append(args))
    with pytest.raises(ValueError, match='UNSET_EXPLICIT_MODEL'):
        m.models_command(cfg, 'start', 'sam')
    assert not started


def test_stopped_model_status_and_stop_do_not_require_weight_paths(tmp_path, monkeypatch):
    from speech_agent.models.lifecycle import models_command
    monkeypatch.delenv('UNSET_UNUSED_MODEL', raising=False)
    cfg = {'model_services': {'enabled': ['sam'], 'state_dir': str(tmp_path)},
           'sam': {'checkpoint': '${UNSET_UNUSED_MODEL}/weights'}}
    assert models_command(cfg, 'status')['services']['sam']['phase'] == 'stopped'
    assert models_command(cfg, 'stop')['services']['sam']['phase'] == 'stopped'


def test_private_records_and_stopped_status(tmp_path):
    from speech_agent.models.lifecycle import private_json, models_command
    path=tmp_path/'private.json'
    private_json(path, {'token':'secret'})
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text())['token'] == 'secret'
    cfg={'model_services':{'state_dir':str(tmp_path)}}
    result=models_command(cfg,'status','sam')
    assert result['services']['sam']['phase'] == 'stopped'
    assert 'secret' not in json.dumps(result)


def test_port_conflict_never_launches_model(tmp_path,monkeypatch):
    from speech_agent.models import lifecycle as model_commands
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); sock.listen()
        config={'sam':{'service_url':f'http://127.0.0.1:{sock.getsockname()[1]}'},
                'model_services':{'state_dir':str(tmp_path)}}
        monkeypatch.setattr(model_commands,'prepare_start',lambda *_:None)
        monkeypatch.setattr(model_commands.subprocess,'Popen',lambda *a,**k:pytest.fail('spawned despite occupied port'))
        with pytest.raises(Exception, match='port|address|Address'):
            model_commands.models_command(config,'start','sam')


def test_new_service_config_resolves_relative_state_path_and_rejects_remote(tmp_path):
    path=tmp_path/'settings.json'
    path.write_text(json.dumps({'model_services':{'state_dir':'services'},'sam':{'service_url':'http://127.0.0.1:18112'}}))
    cfg=load_settings(path)
    assert cfg['model_services']['state_dir'] == str(tmp_path/'services')
    path.write_text(json.dumps({'sam':{'service_url':'http://remote:18112'}}))
    with pytest.raises(ValueError, match='127.0.0.1'): load_settings(path)
    path.write_text(json.dumps({'worker_log_dir':'old-task-logs'}))
    with pytest.raises(ValueError,match='worker_log_dir'):load_settings(path)


def test_run_rejects_unavailable_models_before_creating_project(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import speech_agent.interfaces.cli as cli
    monkeypatch.setattr(cli,'load_credentials',lambda cfg:{})
    monkeypatch.setattr(cli,'verify_runtime',lambda cfg:None)
    monkeypatch.setattr(runtime_checks,'check_qwen_connection',lambda cfg:pytest.fail('Qwen called before service check'))
    output=tmp_path/'project'
    cfg = load_settings(required_engines=())
    cfg['model_services'] = {'state_dir': str(tmp_path/'services'), 'enabled': []}
    from contextlib import contextmanager
    @contextmanager
    def fail_start(config):
        raise RuntimeError('model startup failed')
        yield
    monkeypatch.setattr(cli,'prepared_model_services',fail_start)
    with pytest.raises(Exception,match='model startup failed'):
        cli.run_task(SimpleNamespace(output_dir=output),cfg)
    assert not output.exists()


def test_start_status_stop_real_daemon_and_preserve_logs(tmp_path,monkeypatch):
    """Real HTTP daemon and child processes, replacing only expensive model loading."""
    import subprocess
    import sys
    from speech_agent.models import lifecycle as m
    fixture=tmp_path/'daemon.py'
    fixture.write_text('''import sys
from speech_agent.models.clients import JsonlWorker
from speech_agent.models import bootstrap as model_daemon
code="import json,sys; [(print(json.dumps({'id':(r:=json.loads(line))['id'],'ok':True,'result':{'pid':1}}),flush=True)) for line in sys.stdin]"
def create_worker(config,engine,log_path):
    return JsonlWorker([sys.executable,'-u','-c',code],timeout=3,log_path=log_path)
model_daemon.create_worker=create_worker
model_daemon.main()
''')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    cfg={'sam':{'checkpoint':'fixture','timeout':3,'service_url':f'http://127.0.0.1:{port}'},
         'model_services':{'state_dir':str(tmp_path/'state')}}
    original=subprocess.Popen
    children=[]
    def spawn(command,**kwargs):
        child=original([sys.executable,str(fixture),'--record',command[-1]],**kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(m.subprocess,'Popen',spawn)
    monkeypatch.setattr(m,'prepare_start',lambda *_:None)
    try:
        first=m.models_command(cfg,'start','sam')['services']['sam']
        assert first['loaded'] and first['load_count']==1
        assert m.models_command(cfg,'start','sam')['services']['sam']['pid']==first['pid']
        assert len(children)==1
        record=json.loads((tmp_path/'state/sam.json').read_text())
        assert record['token'] not in json.dumps(first)
        assert (tmp_path/'state/sam.json').stat().st_mode & 0o777 == 0o600
        changed=dict(cfg,sam=dict(cfg['sam'],checkpoint='other'))
        with pytest.raises(Exception,match='different settings'):m.models_command(changed,'start','sam')
        assert m.models_command(cfg,'stop','sam')['services']['sam']['phase']=='stopped'
        assert Path(record['worker_log']).is_file()
        assert m.models_command(cfg,'status','sam')['services']['sam']['phase']=='stopped'
    finally:
        for child in children:
            if child.poll() is None: child.terminate()
            child.wait(timeout=10)


def test_stop_during_preload_does_not_wait_for_start_lock(tmp_path,monkeypatch):
    import sys
    import threading
    import time
    from speech_agent.models import lifecycle as m
    fixture=tmp_path/'slow-daemon.py'
    fixture.write_text('''import sys
from speech_agent.models.clients import JsonlWorker
from speech_agent.models import bootstrap as model_daemon
code="import json,sys,time; [(time.sleep(2),print(json.dumps({'id':json.loads(line)['id'],'ok':True,'result':{}}),flush=True)) for line in sys.stdin]"
model_daemon.create_worker=lambda cfg,engine,log:JsonlWorker([sys.executable,'-u','-c',code],timeout=5,log_path=log)
model_daemon.main()
''')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    cfg={'sam':{'timeout':5,'service_url':f'http://127.0.0.1:{port}'},
         'model_services':{'state_dir':str(tmp_path/'state')}}
    original=m.subprocess.Popen;children=[];errors=[]
    def spawn(command,**kwargs):
        child=original([sys.executable,str(fixture),'--record',command[-1]],**kwargs)
        children.append(child);return child
    monkeypatch.setattr(m.subprocess,'Popen',spawn)
    monkeypatch.setattr(m,'prepare_start',lambda *_:None)
    def start():
        try:m.start_service(cfg,'sam')
        except Exception as exc:errors.append(str(exc))
    thread=threading.Thread(target=start);thread.start()
    try:
        deadline=time.monotonic()+3
        while m.service_status(cfg,'sam')['phase']!='loading' and time.monotonic()<deadline:time.sleep(.01)
        assert m.service_status(cfg,'sam')['phase']=='loading'
        began=time.monotonic()
        assert m.stop_service(cfg,'sam')['phase']=='stopped'
        assert time.monotonic()-began<1.5
        thread.join(timeout=5)
        assert not thread.is_alive() and errors
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
            child.wait(timeout=10)
        thread.join(timeout=5)
