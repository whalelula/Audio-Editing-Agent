"""Project transactions and isolated model-authored Python through the public tool."""
from pathlib import Path
import subprocess

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.configuration.loader import load_config
from speech_agent.execution import TurnContext
from speech_agent.execution.tools import ToolExecutor
from test_service import Engines, Perception


@pytest.fixture
def executor(tmp_path):
    path = tmp_path / 'original.wav'
    sf.write(path, np.tile([.5, -.25], (1600, 1)), 8000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', path)
    project.add_clip(project.original_sample_id)
    config = load_config()
    config['plugins']['python']['enabled'] = True
    tool = ToolExecutor(project, config, engines=Engines(), perception=Perception(),
                        context=TurnContext.create(project.root, 'Test project-bound Python'))
    yield tool
    tool.close()


def execute(tool, code):
    return tool.call('run_python', {'code': code})


def test_worker_receives_printed_and_structured_measurements(executor):
    from speech_agent.execution.worker import WorkerCall

    source_id = executor.project.original_sample_id
    worker = WorkerCall(executor, root_id='root', generation=0, agent_id='worker',
                        call_id='measurement', task='Report rate and peak', input_ids=[source_id],
                        constraints=[], acceptance_criteria=[])
    source = f"sample = project.sample({source_id!r})\n"
    printed = worker.tool('run_python', {'code': source + "print('rate:', sample.sample_rate)"})
    assert printed['stdout'] == 'rate: 8000\n' and printed['result'] is None
    measured = worker.tool('run_python', {'code': source + """
import sys
print('diagnostic', file=sys.stderr)
result = {'peak': np.max(np.abs(sample.data)), 'shape': [np.int64(sample.data.shape[0])],
          'stereo': np.bool_(sample.data.shape[1] == 2)}
"""})
    assert measured['result'] == {'peak': .5, 'shape': [1600], 'stereo': True}
    assert 'stdout' not in measured
    conclusion = printed['stdout'].strip() + f", peak: {measured['result']['peak']}"
    worker.close(status='success', artifact_ids=[], conclusion=conclusion)
    assert worker.result['conclusion'] == 'rate: 8000, peak: 0.5'


def test_long_print_is_marked_without_losing_the_structured_result(executor):
    output = execute(executor, "print('a' * 8000); result = 7")
    assert output['result'] == 7
    assert output['stdout'].startswith('a' * 4000)
    assert output['stdout'].endswith('[truncated]')
    assert len(output['stdout']) < 4100


@pytest.mark.parametrize('expression, correction', [
    ('np.float32(np.nan)', 'finite'),
    ('np.inf', 'finite'),
    ('project.sample(project.original_sample_id)', 'sample_id'),
    ('np.array([1, 2])', 'tolist'),
])
def test_invalid_result_explains_correction_and_leaves_project_unchanged(executor, expression, correction):
    before = executor.project.snapshot()
    with pytest.raises(ValueError, match=correction):
        execute(executor, "project.add_clip(project.original_sample_id)\nresult = " + expression)
    assert Project(executor.project.root).snapshot() == before


def test_printed_diagnostic_survives_script_failure(executor):
    with pytest.raises(ValueError, match=r'(?s)checking peak.*invalid interval'):
        execute(executor, "print('checking peak'); raise ValueError('invalid interval')")


def test_oversized_answer_explains_how_to_retry(executor):
    with pytest.raises(ValueError, match='1 MiB.*compact'):
        execute(executor, "result = 'x' * (1024 * 1024)")


def test_read_only_script_must_return_or_print_its_answer(executor):
    with pytest.raises(ValueError, match='Assign.*result'):
        execute(executor, "sample = project.sample(project.original_sample_id)\nsample.data.shape")
    assert execute(executor, 'result = None')['result'] is None


def test_waveform_analysis_edit_and_delivery(executor):
    project = executor.project
    before = project.sample(project.original_sample_id)
    original = Path(before.file_path).read_bytes()
    output = execute(executor, """
from scipy.signal import lfilter
from speech_agent.perception.features import envelope
sample = project.sample(project.original_sample_id)
x = lfilter([.5], [1.], sample.data, axis=0)
sf.write('half.wav', x, sample.sample_rate, subtype='FLOAT')
candidate = project.import_asset('half.wav')
cid = next(iter(project.snapshot()['playlist']['clips']))
clip = project.update_clip(cid, source_id=candidate.sample_id, gain=project.clip(cid).gain * .5)
mix = render_mix()
result = dict(peak=float(np.max(abs(x))), duration=envelope(x, sample.sample_rate)['duration_seconds'],
              gain=clip.gain, sample=candidate.sample_id, render=mix['render_id'])
""")
    metrics = output['result']
    assert metrics == {'peak': .25, 'duration': .2, 'gain': .5, 'sample': output['new_sample_ids'][0],
                       'render': output['render_id']}
    reopened = Project(project.root)
    np.testing.assert_array_equal(reopened.sample(metrics['sample']).data, before.data * .5)
    assert reopened.snapshot() == project.snapshot()
    report = executor.completion.finish(output['render_id'])
    data, sr = sf.read(report['output_path'])
    assert sr == 8000
    np.testing.assert_array_equal(data, before.data * .25)
    assert Path(before.file_path).read_bytes() == original


def test_root_and_worker_render_reuse_and_turn_scope(executor):
    executor.context.update(call_id='private')
    first = execute(executor, "a = render_mix(); result = render_mix()['render_id']")
    assert first['render_id'] == first['result']
    sid = first['sample_id']
    assert first['new_sample_ids'] == [sid]
    assert first['worker_audio'] == [{'sample_id': sid, 'label': 'mix'}]
    again = execute(executor, "result = render_mix()['sample_id']")
    assert again['result'] == sid and again['render_id'] == first['render_id']
    assert again['new_sample_ids'] == [] and again['worker_audio'] == first['worker_audio']
    assert len(TurnContext.load(executor.context.directory).state['renders']) == 1
    execute(executor, "project.update_clip(next(iter(project.playlist.clips)), gain=.25)")
    with pytest.raises(ValueError, match='stale'):
        executor.completion.finish(first['render_id'])
    executor.context = TurnContext.create(executor.project.root, 'Read previous mix')
    rid = first['render_id']
    assert execute(executor, f"result = sf.info('/project/renders/{rid}.wav').frames")['result'] == 1600
    with pytest.raises(ValueError, match='Unknown render_id'):
        executor.completion.finish(rid)


def test_failed_and_timed_out_batches_never_adopt_files_or_state(executor):
    project = executor.project
    initial = project.snapshot()
    wave_files = set((project.root / 'assets').iterdir())
    staged = """
sf.write('copy.wav', project.sample(project.original_sample_id).data, 8000)
sample = project.import_asset('copy.wav')
project.add_clip(sample.sample_id)
render_mix()
"""
    with pytest.raises(ValueError, match='test failure'):
        execute(executor, staged + "raise ValueError('test failure')")
    executor.config['limits']['python_timeout_seconds'] = 2
    with pytest.raises(subprocess.TimeoutExpired):
        execute(executor, staged + 'while True: pass')
    assert project.snapshot() == initial == Project(project.root).snapshot()
    assert wave_files == set((project.root / 'assets').iterdir())
    assert not list((project.root / 'renders').iterdir())
    assert executor.context.state['renders'] == []
    assert not list((project.root / 'work').glob('python_*'))


def test_environment_and_immutable_project_files(executor, tmp_path, monkeypatch):
    marker = tmp_path / 'private-fixture'
    marker.write_text('outside the project')
    monkeypatch.setenv('PRIVATE_TEST_MARKER', 'host-only')
    result = execute(executor, f"""
import errno, os, socket
audio = Path(project.sample(project.original_sample_id).file_path)
try:
    audio.open('r+').close()
except OSError as exc:
    readonly = exc.errno == errno.EROFS
else:
    readonly = False
result = [readonly, Path({str(marker)!r}).exists(), os.getenv('PRIVATE_TEST_MARKER'),
          [name for _,name in socket.if_nameindex()], Path('/project/turns').exists()]
""")
    assert result['result'] == [True, False, None, ['lo'], False]


def test_midi_notes_use_bound_project(executor):
    from speech_agent.perception.regions import AudioRegion

    project = executor.project
    source = project.sample(project.original_sample_id)
    observed = AudioRegion.create(source.file_path, {'sample_id': source.sample_id}, 0, .2).observed
    note = dict(note_id='n0', pitch=60, start_seconds=.05, end_seconds=.1,
                instrument='piano', program=0, is_drum=False, end_estimated=False)
    midi = project.add_midi([note], observed=observed, model='fixture', parameters={})
    output = execute(executor, f"result = project.midi({midi['midi_id']!r})['notes']")
    assert output['result'] == [note]


def test_clip_replacement_automation_and_crossfade_persist(executor):
    output = execute(executor, """
sid = project.original_sample_id
cid = next(iter(project.playlist.clips))
first, = project.replace_clip(cid, [sid])
second = project.add_clip(sid, position=.1)
project.set_clip_automation(first.clip_id, 'gain', [dict(time=0., value=.25)])
project.set_crossfade(first.clip_id, second.clip_id, .1)
removed = project.add_clip(sid, position=.5)
project.remove_clip(removed.clip_id)
result = [c.clip_id for c in project.clips()]
render_mix()
""")
    project = Project(executor.project.root)
    first, second = output['result']
    assert set(project.playlist.clips) == {first, second}
    assert project.clip(first).gain_automation[0].value == .25
    assert project.playlist.crossfades == [dict(out_clip_id=first, in_clip_id=second,
                                               duration_seconds=.1, curve='equal_power')]
    assert output['renders'][0]['frames'] == 2400


def test_configured_ffmpeg_is_available_to_transform_samples(executor):
    project = executor.project
    script = """
sample = project.sample(project.original_sample_id)
x = process_sample(sample, playback_rate=2., pitch_semitones=4.)
sf.write('rate.wav', x, sample.sample_rate, subtype='FLOAT')
result = project.import_asset('rate.wav').sample_id
"""
    sid = execute(executor, script)['result']
    from speech_agent.audio import process_sample

    expected = process_sample(project.sample(project.original_sample_id),
                              playback_rate=2., pitch_semitones=4., ffmpeg_path=project.ffmpeg_path)
    np.testing.assert_array_equal(project.sample(sid).data, expected)

