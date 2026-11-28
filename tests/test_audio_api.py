"""Standalone audio API and isolated, durable turn state."""
import importlib.util
import json
import subprocess
import sys

import numpy as np


def test_direct_audio_types_and_render_without_agent_dependencies(tmp_path):
    assert importlib.util.find_spec('speech_agent.audio') is not None
    script = '''
import sys
class BlockAgentImports:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'fastapi', 'torch', 'httpx'} or fullname.startswith(('speech_agent.dsh', 'speech_agent.execution.tools', 'speech_agent.models', 'speech_agent.perception.qwen')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockAgentImports())
from speech_agent.audio.types import AudioSample, AudioClip, Playlist
assert 'soundfile' not in sys.modules and 'scipy' not in sys.modules
import numpy as np
from speech_agent.audio import Project, render_clips
sample = AudioSample(np.ones((8, 1)), 8)
clip = AudioClip(sample, gain=.5)
assert clip.source is sample
assert np.array_equal(render_clips([clip], 8, 1, frame_count=8), np.full((8,1), .5))
state = Playlist.new_state()
playlist = Playlist(state)
playlist.set_initial_format(sample)
assert state['sample_rate'] == 8 and playlist.clips is state['clips']
project = Project.create(sys.argv[1], None)
assert 'run' not in project.state and 'instruction' not in project.state
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path / 'audio')], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_turn_context_roundtrip_and_fresh_turn_after_rollback(tmp_path):
    assert importlib.util.find_spec('speech_agent.audio') is not None
    from speech_agent.audio import Project
    from speech_agent.execution import TurnContext
    from speech_agent.execution.turns import TurnTransaction, recover_interrupted_turn
    import soundfile as sf

    source = tmp_path / 'source.wav'
    sf.write(source, np.full((8, 1), .25), 8, subtype='FLOAT')
    project = Project.create(tmp_path / 'audio', source)
    project.add_clip(project.original_sample_id)
    initial = project.playlist.snapshot()
    turn = TurnTransaction(project, 'louder').begin()
    turn.context.consume_tool_call(5)
    turn.context.consume_engine_call('auk', project.original_sample_id, 5)
    turn.context.cache_transcript(project.original_sample_id, {'transcript': 'hello'})
    asset = project.import_asset(source)
    project.update_clip(project.clips()[0].clip_id, source_id=asset.sample_id, gain=2)
    recovered = recover_interrupted_turn(Project(project.root))
    assert recovered['status'] == 'cancelled'
    loaded = TurnContext.load(turn.directory)
    assert loaded.state['tool_calls'] == 1
    assert loaded.state['transcripts'][project.original_sample_id]['transcript'] == 'hello'
    assert loaded.state['status'] == 'cancelled'
    reopened = Project(project.root)
    assert reopened.playlist.snapshot() == initial
    assert asset.sample_id in reopened.state['assets']
    assert not {'run', 'instruction', 'active_turn', 'last_turn_id', 'last_turn_report'} & reopened.state.keys()
    assert TurnContext.index(project.root)['last_turn_id'] == turn.id
    next_turn = TurnTransaction(reopened, 'quieter').begin()
    assert next_turn.context.state['tool_calls'] == 0
    assert next_turn.context.state['engine_attempts'] == {}
    assert next_turn.context.state['transcripts'] == {}
    assert json.loads((turn.directory / 'candidate.json').read_text())['playlist'] != initial


def test_direct_project_tools_and_model_clients_do_not_start_dsh(tmp_path):
    script = '''
import sys
class NoAgent:
    def find_spec(self, name, *args):
        if name.startswith(('speech_agent.dsh', 'speech_agent.interfaces')) or name == 'torch':
            raise AssertionError('Direct API imported agent/runtime: ' + name)
sys.meta_path.insert(0, NoAgent())
from pathlib import Path
import numpy as np
import soundfile as sf
from speech_agent.audio import Project
from speech_agent.execution import TurnContext
from speech_agent.execution.tools import ToolExecutor
from speech_agent.models import EngineManager
root = Path(sys.argv[1])
source = root/'input.wav'
sf.write(source, np.full((80, 1), .2), 8000, subtype='FLOAT')
project = Project.create(root/'project', source)
project.add_clip(project.original_sample_id)
config = {'model_services': {'enabled': []}}
context = TurnContext.create(project.root, 'Reduce gain')
executor = ToolExecutor(project, config, context=context)
clip = project.clips()[0]
executor.call('run_python', {'code': f'project.update_clip({clip.clip_id!r}, gain=.5)'})
render = executor.call('run_python', {'code': 'render_mix()'})['renders'][-1]
actual, rate = sf.read(render['path'])
assert rate == 8000 and np.allclose(actual, .1)
executor.close()
with EngineManager(config) as manager:
    assert manager.workers == {}
assert not any(name.startswith('speech_agent.dsh') for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
