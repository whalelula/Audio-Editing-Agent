"""Startup ownership using a real daemon and cheap child worker."""
import io
import json
import socket
import sys
import threading
import time
from contextlib import contextmanager

import pytest
from speech_agent.configuration.loader import load_settings

from speech_agent.models import lifecycle as m


@pytest.fixture
def daemons(tmp_path, monkeypatch):
    fixture = tmp_path/'daemon.py'
    fixture.write_text('''import sys
from speech_agent.models.clients import JsonlWorker
from speech_agent.models import bootstrap as model_daemon
code="import json,sys,time; [(time.sleep(.12),print(json.dumps({'id':(r:=json.loads(line))['id'],'ok':True,'result':{'op':r['op']}}),flush=True)) for line in sys.stdin]"
model_daemon.create_worker=lambda cfg,engine,log:JsonlWorker([sys.executable,'-u','-c',code],timeout=3,log_path=log)
model_daemon.main()
''')
    cfg={'model_services':{'enabled':['sam'],'state_dir':str(tmp_path/'state')}}
    for engine in ('sam','auk','stable_audio','ace_step'):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            cfg[engine]={'checkpoint':'fixture','timeout':3,'service_url':f'http://127.0.0.1:{sock.getsockname()[1]}'}
    original=m.subprocess.Popen
    children=[]
    def spawn(command, **kwargs):
        child=original([sys.executable,str(fixture),'--record',command[-1]],**kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(m.subprocess,'Popen',spawn)
    monkeypatch.setattr(m,'prepare_start',lambda *_:None)
    yield cfg,children
    for child in children:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=10)


def test_owned_bootstrap_nested_borrower_and_owner_exit(daemons):
    cfg,children=daemons
    output=io.StringIO()
    with m.prepared_model_services(cfg, output=output) as owner:
        assert owner['sam']['loaded'] and owner['sam']['owned']
        with m.prepared_model_services(cfg) as borrower:
            assert borrower['sam']['pid']==owner['sam']['pid']
            assert borrower['sam']['instance_id']==owner['sam']['instance_id']
            assert borrower['sam']['load_count']==1 and not borrower['sam']['owned']
            assert 'token' not in json.dumps(borrower)
        assert m.service_status(cfg,'sam')['loaded']
    assert len(children)==1 and m.service_status(cfg,'sam')['phase']=='stopped'
    assert 'sam' in output.getvalue()


def test_borrowed_unloaded_is_prepared_without_inference(daemons):
    cfg,_=daemons
    first=m.start_service(cfg,'sam')
    record=m.read_record(m.state_dir(cfg),'sam')
    rid='1'*32
    m.http_call(record['url'],record['token'],'POST','/requests',
                {'request_id':rid,'settings':first['settings'],'arguments':{'op':'separate'}})
    deadline=time.monotonic()+2
    while not m.service_status(cfg,'sam')['busy'] and time.monotonic()<deadline:
        time.sleep(.005)
    m.http_call(record['url'],record['token'],'POST','/requests/'+rid+'/cancel')
    assert not m.service_status(cfg,'sam')['loaded']
    with m.prepared_model_services(cfg) as ready:
        assert ready['sam']['loaded'] and ready['sam']['load_count']==2
        assert not ready['sam']['owned']
    assert m.service_status(cfg,'sam')['loaded']


def test_prepare_http_validates_and_only_loads(tmp_path):
    from test_model_services import host,endpoint
    h=host(tmp_path)
    with endpoint(h) as url:
        h.worker.close()
        rid='2'*32
        result=m.http_call(url,'test-token','POST','/prepare',{'request_id':rid,'settings':h.settings})
        assert result['status']=='queued'
        deadline=time.monotonic()+3
        while h.result(rid)['status'] not in {'completed','failed'} and time.monotonic()<deadline:
            time.sleep(.01)
        assert h.result(rid)['status']=='completed' and h.status()['load_count']==2
        assert h.result(rid)['result']=={'loaded':True}
        with pytest.raises(Exception,match='Expected'):
            m.http_call(url,'test-token','POST','/prepare',{'request_id':'3'*32,'settings':h.settings,'arguments':{}})


def test_bootstrap_waits_existing_loading_and_concurrent_start(daemons):
    cfg,children=daemons
    owners=[]
    entered=threading.Event()
    release=threading.Event()
    errors=[]
    def start():
        try:
            with m.prepared_model_services(cfg) as services:
                owners.append(services['sam']['owned'])
                entered.set()
                release.wait(3)
        except BaseException as exc:
            errors.append(exc)
    threads=[threading.Thread(target=start) for _ in range(2)]
    for thread in threads:thread.start()
    deadline=time.monotonic()+3
    while len(owners)<2 and time.monotonic()<deadline:time.sleep(.01)
    release.set()
    for thread in threads:thread.join(5)
    assert not errors and sorted(owners)==[False,True] and len(children)==1


def test_all_selected_models_loaded_even_with_disabled_tools(daemons):
    cfg,_=daemons
    cfg['model_services']['enabled']=['sam','auk','stable_audio','ace_step']
    cfg['plugins']={'separation':{'enabled':False},'generation':{'enabled':False},'editing':{'enabled':False}}
    with m.prepared_model_services(cfg) as ready:
        assert set(ready)=={'sam','auk','stable_audio','ace_step'}
        assert all(status['loaded'] for status in ready.values())
    assert all(m.service_status(cfg,e)['phase']=='stopped' for e in ready)


def test_partial_failure_preserves_borrowed_and_cleans_owned(daemons):
    cfg,_=daemons
    m.start_service(cfg,'sam')
    cfg['model_services']['enabled']=['sam','auk','stable_audio']
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1',0));occupied.listen()
        cfg['stable_audio']['service_url']=f'http://127.0.0.1:{occupied.getsockname()[1]}'
        with pytest.raises(Exception):
            with m.prepared_model_services(cfg):pytest.fail('startup succeeded')
    assert m.service_status(cfg,'sam')['loaded']
    assert m.service_status(cfg,'auk')['phase']=='stopped'


def test_owned_exit_preserves_replaced_record_identity(daemons):
    cfg,_=daemons
    with m.prepared_model_services(cfg):
        directory=m.state_dir(cfg)
        record=m.read_record(directory,'sam')
        m.private_json(directory/'sam.json',{**record,'instance_id':'replacement'})
    assert m.alive(record)


def test_alive_identity_mismatch_and_config_mismatch_fail_without_stop(daemons):
    cfg,_=daemons
    m.start_service(cfg,'sam')
    changed={**cfg,'sam':{**cfg['sam'],'checkpoint':'other'}}
    with pytest.raises(Exception,match='different settings'):
        with m.prepared_model_services(changed):pass
    directory=m.state_dir(cfg)
    record=m.read_record(directory,'sam')
    m.private_json(directory/'sam.json',{**record,'instance_id':'foreign'})
    with pytest.raises(Exception,match='identity'):
        with m.prepared_model_services(cfg):pass
    assert m.alive(record)


def test_start_lock_wait_is_bounded(tmp_path):
    cfg={'model_services':{'enabled':['sam'],'state_dir':str(tmp_path)},'sam':{'timeout':.05}}
    with m.service_lock(tmp_path,'sam.start'):
        began=time.monotonic()
        with pytest.raises(Exception,match='timed out'):
            with m.prepared_model_services(cfg):pass
        assert time.monotonic()-began<1


def test_chat_bootstrap_once_across_session_commands_and_before_input(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import speech_agent.interfaces.chat as chat
    calls=[]
    @contextmanager
    def prepared(config, *, output=None):
        calls.append('ready')
        try:yield {}
        finally:calls.append('closed')
    monkeypatch.setattr(chat,'prepared_model_services',prepared,raising=False)
    commands=iter(['/new','/fork','/sessions','/exit'])
    def input_fn(_):
        command=next(commands)
        assert calls==['ready']
        return command
    assert chat.run_chat(SimpleNamespace(sessions_dir=tmp_path/'sessions'),
                         {'model_services':{'enabled':[]}},input_fn=input_fn,output=io.StringIO())==0
    assert calls==['ready','closed']


def test_run_bootstrap_failure_precedes_project_creation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import speech_agent.interfaces.cli as cli
    monkeypatch.setattr(cli,'load_credentials',lambda _: {})
    monkeypatch.setattr(cli,'verify_runtime',lambda _:None)
    @contextmanager
    def failed(config, *, output=None):
        raise RuntimeError('bootstrap unavailable')
        yield
    monkeypatch.setattr(cli,'prepared_model_services',failed,raising=False)
    with pytest.raises(RuntimeError,match='bootstrap unavailable'):
        config = load_settings(required_engines=())
        config['model_services'] = {'enabled': []}
        cli.run_task(SimpleNamespace(output_dir=tmp_path/'out'), config)
    assert not (tmp_path/'out').exists()


def test_turn_preflight_allows_unloaded_worker_for_recovery(tmp_path):
    from test_model_services import host,endpoint
    from speech_agent.installation.runtime import check_model_services
    h=host(tmp_path)
    h.config['sam']['checkpoint']=str(tmp_path/'fixture')
    h.settings['checkpoint']=str(tmp_path/'fixture')
    with endpoint(h) as url:
        cfg={**h.config, 'loop': load_settings(required_engines=())['loop'], 'sam':{**h.config['sam'],'service_url':url},
             'model_services':{'state_dir':str(tmp_path),'enabled':['sam']}}
        (tmp_path/'sam.json').write_text(json.dumps({'url':url,'token':'test-token'}))
        h.worker.close()
        h.slots[0]['phase']='unloaded'
        assert check_model_services(cfg)['sam']['phase']=='unloaded'


def test_registry_write_failure_reaps_new_child(daemons, monkeypatch):
    cfg,children=daemons
    real=m.private_json
    def write(path, value):
        if path==m.state_dir(cfg)/'sam.json':
            raise OSError('registry write failed')
        return real(path,value)
    monkeypatch.setattr(m,'private_json',write)
    with pytest.raises(OSError,match='registry write failed'):
        with m.prepared_model_services(cfg):pass
    assert len(children)==1 and children[0].poll() is not None


def test_exit_reports_unreachable_owned_but_cleans_other_owned(daemons, monkeypatch):
    cfg,children=daemons
    cfg['model_services']['enabled']=['sam','auk']
    real=m.http_call
    def unavailable(url,token,method,path,*args,**kwargs):
        if url==cfg['auk']['service_url'] and path=='/health':
            raise m.EngineError('owned health unavailable')
        return real(url,token,method,path,*args,**kwargs)
    with pytest.raises(m.EngineError,match='owned health unavailable'):
        with m.prepared_model_services(cfg):
            monkeypatch.setattr(m,'http_call',unavailable)
    assert m.service_status(cfg,'sam')['phase']=='stopped'
    assert len(children)==2


def test_borrowed_prepare_timeout_cancels_only_its_job(daemons):
    cfg,_=daemons
    m.start_service(cfg,'sam')
    record=m.read_record(m.state_dir(cfg),'sam')
    first='4'*32
    status=m.service_status(cfg,'sam')
    m.http_call(record['url'],record['token'],'POST','/requests',
               {'request_id':first,'settings':status['settings'],'arguments':{'op':'separate'}})
    deadline=time.monotonic()+2
    while not m.service_status(cfg,'sam')['busy'] and time.monotonic()<deadline:time.sleep(.005)
    m.http_call(record['url'],record['token'],'POST','/requests/'+first+'/cancel')
    cfg['sam']['timeout']=.05
    with pytest.raises(Exception,match='timed out'):
        with m.prepared_model_services(cfg):pass
    assert m.alive(record)
    assert m.http_call(record['url'],record['token'],'GET','/requests/'+first)['status']=='cancelled'


def test_alive_unreachable_service_is_never_stopped(daemons, monkeypatch):
    cfg,_=daemons
    m.start_service(cfg,'sam')
    record=m.read_record(m.state_dir(cfg),'sam')
    def unavailable(*args, **kwargs):raise m.EngineError('unreachable alive daemon')
    monkeypatch.setattr(m,'http_call',unavailable)
    with pytest.raises(m.EngineError,match='unreachable alive daemon'):
        with m.prepared_model_services(cfg):pass
    assert m.alive(record)


@pytest.mark.parametrize('command', ['doctor','render','status'])
def test_unrelated_cli_commands_never_prepare_models(tmp_path,monkeypatch,command,capsys):
    import speech_agent.interfaces.cli as cli
    monkeypatch.setattr(cli,'load_config',lambda _: {'dsp':{'ffmpeg_path':'ffmpeg'},
                                                        'model_services':{'enabled':['sam'],'state_dir':str(tmp_path)}})
    monkeypatch.setattr(cli,'prepared_model_services',lambda *_:pytest.fail('unexpected model startup'))
    monkeypatch.setattr(m,'prepared_model_services',lambda *_:pytest.fail('unexpected model startup'))
    if command=='doctor':
        monkeypatch.setattr(cli,'doctor',lambda _: {'ready':True})
        arguments=['doctor']
    elif command=='render':
        class Project:
            def __init__(self,*_):pass
            def export(self):return {'output_path':'fixture.wav'}
        monkeypatch.setattr(cli,'Project',Project)
        arguments=['render','--project',str(tmp_path)]
    else:
        arguments=['models','status']
    assert cli.main(arguments)==0


def test_expired_startup_budget_never_launches(daemons,monkeypatch):
    cfg,children=daemons
    cfg['sam']['timeout']=.03
    monkeypatch.setattr(m,'prepare_start',lambda *_:time.sleep(.06))
    with pytest.raises(m.EngineError,match='timed out'):
        with m.prepared_model_services(cfg):pass
    assert not children


def test_owned_exit_preserves_mismatching_health_identity(daemons,monkeypatch):
    cfg,children=daemons
    real=m.http_call
    def replaced(url,token,method,path,*args,**kwargs):
        result=real(url,token,method,path,*args,**kwargs)
        if path=='/health':result['instance_id']='foreign-health'
        return result
    with m.prepared_model_services(cfg):
        monkeypatch.setattr(m,'http_call',replaced)
    assert children[0].poll() is None


def test_startup_failure_preserves_replaced_health_identity(daemons,monkeypatch):
    cfg,children=daemons
    cfg['sam']['timeout']=.4
    real=m.http_call
    def replaced(url,token,method,path,*args,**kwargs):
        result=real(url,token,method,path,*args,**kwargs)
        if path=='/health':result['instance_id']='foreign-health'
        return result
    monkeypatch.setattr(m,'http_call',replaced)
    with pytest.raises(m.EngineError,match='timed out|identity'):
        with m.prepared_model_services(cfg):pass
    assert children[0].poll() is None


def test_cli_run_reports_startup_and_owned_cleanup_failure_safely(daemons,tmp_path,monkeypatch,capsys):
    import speech_agent.interfaces.cli as cli
    cfg,children=daemons
    cfg['loop'] = load_settings(required_engines=())['loop']
    secret='task2-private-fixture-secret'
    monkeypatch.setenv('TASK2_CLEANUP_KEY',secret)
    cfg['deepseek']={'api_key_env':'TASK2_CLEANUP_KEY'}
    cfg['model_services']['enabled']=['sam','auk']
    monkeypatch.setattr(cli,'load_config',lambda _:cfg)
    monkeypatch.setattr(cli,'load_credentials',lambda _: {})
    monkeypatch.setattr(cli,'verify_runtime',lambda _:None)
    real=m.http_call
    def fail_shutdown(url,token,method,path,*args,**kwargs):
        if url==cfg['sam']['service_url'] and path=='/shutdown':
            raise m.EngineError('owned shutdown unavailable: '+secret)
        return real(url,token,method,path,*args,**kwargs)
    monkeypatch.setattr(m,'http_call',fail_shutdown)
    with socket.socket() as occupied:
        occupied.bind(('127.0.0.1',0));occupied.listen()
        cfg['auk']['service_url']=f'http://127.0.0.1:{occupied.getsockname()[1]}'
        result=cli.main(['run','--instruction','test','--output-dir',str(tmp_path/'out')])
    captured=capsys.readouterr()
    assert result==2 and not (tmp_path/'out').exists()
    assert 'Address already in use' in captured.err
    assert 'Owned cleanup failed' in captured.err and 'owned shutdown unavailable' in captured.err
    assert secret not in captured.err and '[REDACTED]' in captured.err
    assert len(children)==1 and children[0].poll() is None


def test_cli_models_start_reports_preload_and_child_cleanup_failure_safely(daemons,monkeypatch,capsys):
    import speech_agent.interfaces.cli as cli
    cfg,children=daemons
    secret='task2-start-private-fixture'
    monkeypatch.setenv('TASK2_START_KEY',secret)
    cfg['deepseek']={'api_key_env':'TASK2_START_KEY'}
    cfg['sam']['timeout']=.04
    monkeypatch.setattr(cli,'load_config',lambda _:cfg)
    def fail_stop(*args):raise m.EngineError('owned child cleanup unavailable: '+secret)
    monkeypatch.setattr(m,'_stop_owned',fail_stop)
    assert cli.main(['models','start','--engine','sam'])==2
    captured=capsys.readouterr()
    assert 'timed out' in captured.err
    assert 'Owned startup cleanup failed' in captured.err and 'owned child cleanup unavailable' in captured.err
    assert secret not in captured.err and '[REDACTED]' in captured.err
    assert len(children)==1 and children[0].poll() is not None
