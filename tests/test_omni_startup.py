import speech_agent.installation.runtime as runtime_checks
import speech_agent.interfaces.http as http
import speech_agent.execution.sessions as execution_sessions
from speech_agent.execution.router import ToolRouter
from speech_agent.execution.sessions import SessionCoordinator
from contextlib import nullcontext
from harness_helpers import active_session, IdleConversation
import contextlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from speech_agent.execution.tools import ToolExecutor
from test_omni_lens import Observer
from test_service import Engines


def test_single_task_reaches_llm_before_qwen_and_can_call_listen(tmp_path, monkeypatch):
    import speech_agent.interfaces.cli as cli
    from speech_agent.perception import process as perception_process
    import speech_agent.dsh.profile as launch_dsh
    key = tmp_path / 'bad-qwen-key'
    key.write_text('invalid unused credential file')
    config = {'dsh': {}, 'deepseek': {}, 'qwen': {'provider': 'cloud', 'cloud': {'api_key_file': str(key)}}}
    observer = Observer()
    monkeypatch.setattr(cli, 'load_credentials', lambda cfg: {'dsh': True} if set(cfg) == {'dsh'} else (_ for _ in ()).throw(AssertionError('Qwen credentials loaded before tools')))
    monkeypatch.setattr(cli, 'verify_runtime', lambda cfg: None)
    monkeypatch.setattr(runtime_checks, 'check_model_services', lambda cfg: None)
    monkeypatch.setattr(cli, 'prepared_model_services', lambda config: nullcontext({}))
    monkeypatch.setattr(runtime_checks, 'check_qwen_connection', lambda cfg: (_ for _ in ()).throw(AssertionError('Qwen probed before LLM')))
    monkeypatch.setattr(cli, 'environment_record', lambda cfg: {})
    monkeypatch.setattr(perception_process, 'BoundedQwenPerception', lambda cfg: observer)
    services = []

    @contextlib.contextmanager
    def backend(service):
        services.append(service)
        yield ('http://localhost:1', 'token')

    def run(task, *args, on_event=None, root_id=None):
        assert not observer.calls
        assert 'initial audio profile' not in task.lower()
        from functools import partial
        call = partial(services[0].call, root_id=root_id, generation=1, agent_id=root_id)
        call('omni_listen', {'sample_id': json.loads(task)['original_sample_id'], 'question': 'What is audible?'})
        render = call('mixing_render', {})
        call('omni_listen', {'question': 'Describe audible speech, music and any artifacts', 'render_id': render['render_id']})
        call('workflow_finish', {'render_id': render['render_id']})
        return subprocess.CompletedProcess([], 0, '', '')
    monkeypatch.setattr(cli, 'backend', backend)
    monkeypatch.setattr(launch_dsh, 'run_dsh', run)
    src = tmp_path / 'audio.wav'
    sf.write(src, np.ones(800) * 0.1, 8000)
    assert cli.run_task(SimpleNamespace(audio=src, instruction='Keep unchanged', output_dir=tmp_path / 'out'), config) == 0
    assert [r[0] for r in observer.calls] == ['listen', 'listen']


def test_chat_preflight_does_not_depend_on_qwen(monkeypatch):
    import speech_agent.installation.runtime as checks
    import speech_agent.interfaces.chat as chat
    calls=[]
    monkeypatch.setattr(checks,'load_credentials',lambda cfg:calls.append(set(cfg)) or {'dsh':True})
    monkeypatch.setattr(checks,'verify_runtime',lambda cfg:None)
    monkeypatch.setattr(checks,'check_model_services',lambda cfg:None)
    monkeypatch.setattr(checks,'check_qwen_connection',lambda cfg: (_ for _ in ()).throw(AssertionError('Qwen probed')))
    execution_sessions.preflight({'dsh':{},'deepseek':{},'qwen':{'provider':'remote'}})
    assert calls==[{'dsh'}]


def test_chat_each_turn_starts_without_analysis(tmp_path, monkeypatch):
    import speech_agent.interfaces.chat as chat
    from speech_agent.execution.session_store import SessionStore
    source = tmp_path / 'audio.wav'
    sf.write(source, np.ones(800) * 0.1, 8000)
    store = SessionStore(tmp_path / 'sessions')
    sid = SessionCoordinator(store, {}, backend_factory=http.backend).create(audio=source)
    observer = Observer()
    monkeypatch.setattr(execution_sessions, 'preflight', lambda cfg: None)

    class Conversation(IdleConversation):

        def __init__(self, **kw):
            self.completed_turns = 0

        def start(self):
            pass

        def close(self):
            pass

        def run(self, task, on_event=None):
            assert 'initial_audio_profile' not in task
            # Earlier turns deliberately listened once. Entering this turn must
            # not add automatic analysis before the model chooses its tools.
            assert len(observer.calls) == self.completed_turns
            assert all(c[0] == 'listen' for c in observer.calls)
            s = active.proxy.current
            r = s.call('mixing_render', {})
            s.call('omni_listen', {'question': 'Describe audible speech, music and any artifacts', 'render_id': r['render_id']})
            s.call('workflow_finish', {'render_id': r['render_id']})
            self.completed_turns += 1
            assert len(observer.calls) == self.completed_turns
            return {'returncode': 0, 'final_response': 'done'}
    with active_session(store, sid, {}, conversation_factory=Conversation, service_factory=lambda p, c, *, context: ToolExecutor(p, c, engines=Engines(), perception=observer, context=context)) as active:
        assert active.execute('Keep unchanged')['committed']
        assert active.execute('Keep unchanged again')['committed']
    assert [c[0] for c in observer.calls] == ['listen', 'listen']


def test_both_dsh_profiles_wait_for_omni_tool_registration(tmp_path):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    import speech_agent.dsh.profile as launch_dsh
    cfg={'dsh':{},'deepseek':{'model':'deepseek-chat'},'_installation':{'dsh':{'source_dir':'/source','node_path':'/node'}}}
    prepared_run=launch_dsh.prepare_session_launch(tmp_path/'run','http://localhost:1','token',cfg)
    prepared_chat=launch_dsh.prepare_session_launch(tmp_path/'chat','http://localhost:1','token',cfg)
    run=(Path(prepared_run['profile_path'])/'cordis.patch.yml').read_text()
    chat=(Path(prepared_chat['profile_path'])/'cordis.patch.yml').read_text()
    assert '/audio-plugins/lib/omni-lens/index.js' in run and '/audio-plugins/lib/omni-lens/index.js' in chat
    assert 'omniLensReady' in run
    assert 'omniLensReady' in chat
