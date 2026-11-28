import speech_agent.installation.runtime as runtime_checks
import speech_agent.interfaces.http as http
import speech_agent.execution.sessions as execution_sessions
from speech_agent.execution.sessions import SessionCoordinator
from contextlib import nullcontext
from harness_helpers import active_session, IdleConversation
import contextlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from speech_agent.configuration.loader import load_config, load_settings
from speech_agent.execution.tools import ToolExecutor
from test_omni_lens import Observer
from test_service import Engines


def test_single_task_renders_directly_without_qwen(tmp_path,monkeypatch):
    import speech_agent.interfaces.cli as cli
    from speech_agent.perception import process as perception_process
    import speech_agent.dsh.profile as launch_dsh
    config = load_settings(required_engines=())
    config['model_services'] = {'enabled': []}
    observer=Observer()
    monkeypatch.setattr(cli,'load_credentials',lambda cfg: {'dsh':True} if set(cfg)=={'dsh'} else (_ for _ in ()).throw(AssertionError('Unexpected credential lookup before tools')))
    monkeypatch.setattr(cli,'verify_runtime',lambda cfg:None)
    monkeypatch.setattr(runtime_checks,'check_model_services',lambda cfg:None)
    monkeypatch.setattr(cli, 'prepared_model_services', lambda config: nullcontext({}))
    monkeypatch.setattr(runtime_checks,'check_qwen_connection',lambda cfg: (_ for _ in ()).throw(AssertionError('Qwen probed before LLM')))
    monkeypatch.setattr(cli,'environment_record',lambda cfg:{})
    monkeypatch.setattr(perception_process,'BoundedQwenPerception',lambda cfg:observer)
    services=[]
    @contextlib.contextmanager
    def backend(service):
        services.append(service)
        yield 'http://localhost:1','token'
    def run(task,*args,on_event=None,root_id=None):
        assert not observer.calls
        assert 'initial audio profile' not in task.lower()
        from functools import partial
        call=partial(services[0].call, root_id=root_id, generation=1, agent_id=root_id)
        original = json.loads(task)['original_sample_id']
        call('run_python', {'code': f"project.add_clip({original!r})"})
        render=call('run_python', {'code': 'render_mix()'})
        call('workflow_finish',{'render_id':render['render_id']})
        return subprocess.CompletedProcess([],0,'','')
    monkeypatch.setattr(cli,'backend',backend)
    monkeypatch.setattr(launch_dsh,'run_dsh',run)
    src=tmp_path/'audio.wav';sf.write(src,np.ones(800)*.1,8000)
    assert cli.run_task(SimpleNamespace(audio=src,instruction='Keep unchanged',output_dir=tmp_path/'out'),config)==0
    assert observer.calls == []


def test_chat_preflight_does_not_depend_on_qwen(monkeypatch):
    import speech_agent.installation.runtime as checks
    import speech_agent.interfaces.chat as chat
    calls=[]
    monkeypatch.setattr(checks,'load_credentials',lambda cfg:calls.append(set(cfg)) or {'dsh':True})
    monkeypatch.setattr(checks,'verify_runtime',lambda cfg:None)
    monkeypatch.setattr(checks,'check_model_services',lambda cfg:None)
    monkeypatch.setattr(checks,'check_qwen_connection',lambda cfg: (_ for _ in ()).throw(AssertionError('Qwen probed')))
    config = load_settings(required_engines=())
    config['model_services'] = {'enabled': []}
    execution_sessions.preflight(config)
    assert calls==[{'dsh'}]


def test_chat_each_turn_starts_without_analysis(tmp_path,monkeypatch):
    import speech_agent.interfaces.chat as chat
    from speech_agent.execution.session_store import SessionStore
    source=tmp_path/'audio.wav';sf.write(source,np.ones(800)*.1,8000)
    store=SessionStore(tmp_path/'sessions'); sid=SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source)
    observer=Observer()
    monkeypatch.setattr(execution_sessions,'preflight',lambda cfg:None)
    class Conversation(IdleConversation):
        def __init__(self,**kw):pass
        def start(self):pass
        def close(self):pass
        def run(self, task, on_event=None, *, root_id, generation):
            assert 'initial_audio_profile' not in task
            assert observer.calls == []
            from functools import partial
            call = partial(active.proxy.call, root_id=root_id, generation=generation, agent_id=root_id)
            state = call('run_python', {'code': 'result = project.snapshot()'})['result']
            if not state['playlist']['clips']:
                call('run_python', {'code': f"project.add_clip({state['original_sample_id']!r})"})
            r=call('run_python', {'code': 'render_mix()'})
            call('workflow_finish',{'render_id':r['render_id']})
            return {'returncode':0,'final_response':'done'}
    config = load_settings(required_engines=())
    with active_session(store,sid,config,conversation_factory=Conversation,
            service_factory=lambda p,c, *, context:ToolExecutor(p,c,engines=Engines(),perception=observer, context=context)) as active:
        assert active.execute('Keep unchanged')['committed']
        assert active.execute('Keep unchanged again')['committed']
    assert observer.calls == []


def test_dsh_profile_waits_for_python_registration(tmp_path):
    from speech_agent.dsh.profile import prepare_session_launch
    prepared = prepare_session_launch(tmp_path/'run', 'http://localhost:1', 'token', load_config())
    rows = json.loads((Path(prepared['profile_path'])/'cordis.patch.yml').read_text())
    patches = {row['id']: row for row in rows[1:]}
    assert patches['speech-python']['config']['toolNames'] == ['run_python']
    assert 'speechPythonReady' in patches['session-control']['inject']
    assert 'speech-omni-lens' not in patches
