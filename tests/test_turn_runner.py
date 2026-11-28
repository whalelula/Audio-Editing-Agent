"""Execution decisions are independent of a terminal or a DSH process."""
from audio_scenarios import rendered_mix
import json

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.configuration.loader import load_settings
from speech_agent.execution import TurnContext
from test_service import Engines, Perception


@pytest.mark.parametrize('ending,status,gain', [
    ('complete', 'completed', 2), ('unfinished', 'incomplete', 1),
    ('stop', 'uncertain', 1), ('error', 'agent_error', 1),
    ('interrupt', 'cancelled', 1), ('close_error', 'agent_error', 1),
])
@pytest.mark.parametrize('output_at_root', [False, True])
def test_runner_preserves_candidates_and_commits_only_finished_audio(tmp_path, ending, status, gain, output_at_root):
    from speech_agent.execution.runner import TurnRunner
    from speech_agent.execution.router import ToolRouter
    from speech_agent.execution.tools import ToolExecutor

    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    project.add_clip(project.original_sample_id)
    router = ToolRouter({})
    class Worker(Engines):
        def close(self):
            if ending == 'close_error':
                raise RuntimeError('worker close failed')
    def factory(project, config, *, context):
        return ToolExecutor(project, config, engines=Worker(), perception=Perception(), context=context)
    runner = TurnRunner(project, {}, router=router, service_factory=factory)
    def execute(context):
        tool = router.current
        clip = project.clips()[0]
        tool.project.update_clip(clip.clip_id, gain=2)
        tool.call('sam-separation-tool', {'sample_id': project.original_sample_id, 'description': 'speech'})
        if ending == 'stop':
            tool.call('workflow_stop', {'reason': 'cannot establish requested result'})
        elif ending in {'complete', 'close_error'}:
            render = rendered_mix(tool)
            tool.call('workflow_finish', {'render_id': render['render_id']})
        elif ending == 'error':
            raise RuntimeError('agent failed')
        elif ending == 'interrupt':
            raise KeyboardInterrupt()
        return {'returncode': 0, 'final_response': 'finished'}
    report = runner.run('Increase volume', execute, root_id='test-root', generation=1,
                        output_dir=project.root if output_at_root else None)
    assert report['status'] == status
    assert report['committed'] is (status == 'completed')
    assert project.clips()[0].gain == gain
    assert len(project.state['assets']) == 3  # input and retained target/residual
    assert not TurnContext.index(project.root)['active_turn']
    assert router.current is None
    context = TurnContext.latest(project.root)
    assert context.output_directory == (project.root if output_at_root else context.directory)
    assert json.loads((context.directory / 'report.json').read_text()) == report


def test_direct_tool_executor_renders_and_finishes_without_dsh(tmp_path):
    from speech_agent.execution.tools import ToolExecutor
    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source)
    context = TurnContext.create(project.root, 'Double volume')
    tools = ToolExecutor(project, {'model_services': {'enabled': []}}, context=context)
    assert not project.clips()
    tools.project.add_clip(project.original_sample_id, gain=2)
    render = rendered_mix(tools)
    report = tools.call('workflow_finish', {'render_id': render['render_id']})
    assert report['status'] == 'completed'
    data, _ = sf.read(report['output_path'])
    assert float(data.max()) == pytest.approx(.2)
    tools.close()


@pytest.mark.parametrize('entry', ['run', 'chat'])
@pytest.mark.parametrize('ending', ['complete', 'unfinished', 'interrupt'])
def test_entrypoints_apply_same_commit_and_rollback_decision(tmp_path, monkeypatch, capsys, entry, ending):
    """Changing either entry to bypass the runner must not weaken completion rules."""
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace
    import speech_agent.interfaces.cli as cli
    import speech_agent.execution.sessions as sessions
    import speech_agent.execution.tools as tools
    import speech_agent.dsh.profile as profile
    from speech_agent.execution.session_store import SessionStore
    from harness_helpers import IdleConversation

    source = tmp_path / 'input.wav'
    sf.write(source, np.ones(2400) * .1, 24000, subtype='FLOAT')
    executor = tools.ToolExecutor
    def factory(project, config, *, context):
        return executor(project, config, engines=Engines(), perception=Perception(), context=context)
    def edit(router):
        tool = router.current
        tool.project.add_clip(tool.project.original_sample_id, gain=2)
        if ending == 'interrupt':
            raise KeyboardInterrupt()
        if ending == 'complete':
            render = rendered_mix(tool)
            tool.call('workflow_finish', {'render_id': render['render_id']})

    active_router = []
    @contextmanager
    def backend(router):
        active_router.append(router)
        yield 'http://fixture', 'fixture-token'

    if entry == 'run':
        monkeypatch.setattr(cli, 'load_credentials', lambda config: {'dsh': True})
        monkeypatch.setattr(cli, 'verify_runtime', lambda config: None)
        monkeypatch.setattr(cli, 'environment_record', lambda config: {})
        monkeypatch.setattr(cli, 'prepared_model_services', lambda config: nullcontext())
        monkeypatch.setattr(cli, 'backend', backend)
        monkeypatch.setattr(tools, 'ToolExecutor', factory)
        def run_dsh(*args, **kwargs):
            edit(active_router[0])
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        monkeypatch.setattr(profile, 'run_dsh', run_dsh)
        path = tmp_path / 'run'
        config = load_settings(required_engines=())
        config['model_services'] = {'enabled': []}
        code = cli.run_task(SimpleNamespace(output_dir=path, audio=source, instruction='Louder'), config)
        report = json.loads(capsys.readouterr().out)
        assert code == (0 if ending == 'complete' else 2)
    else:
        monkeypatch.setattr(sessions, 'preflight', lambda config: None)
        class Conversation(IdleConversation):
            def __init__(self, **kwargs): pass
            def start(self): pass
            def close(self): pass
            def run(self, task, on_event=None, *, root_id, generation):
                edit(active_router[0].routes[root_id])
                return {'returncode': 0}
        store = SessionStore(tmp_path / 'sessions')
        with sessions.SessionCoordinator(store, {}, backend_factory=backend,
                conversation_factory=Conversation, service_factory=factory) as coordinator:
            sid = coordinator.create(audio=source)
            report = coordinator.activate(sid).execute('Louder')
            path = store.path(sid) / 'project'
    assert report['status'] == {'complete': 'completed', 'unfinished': 'incomplete', 'interrupt': 'cancelled'}[ending]
    assert report['committed'] is (ending == 'complete')
    if ending == 'complete':
        assert Project(path).clips()[0].gain == 2
    else:
        assert not Project(path).clips()
    assert TurnContext.index(path)['active_turn'] is None
