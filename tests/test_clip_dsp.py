"""Clip gain automation and equal-power transitions in the Playlist and project-bound Python."""
from audio_scenarios import rendered_mix
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.configuration.loader import load_config
from speech_agent.dsh.profile import build_profile
from speech_agent.execution import TurnContext
from speech_agent.execution.router import ToolRouter
from speech_agent.execution.tools import ToolExecutor
from test_service import Engines, Perception, call


SR = 48000
POINTS = [{'time': 0, 'value': 1}, {'time': 1.75, 'value': .5}]


def executor(project):
    return ToolExecutor(project, load_config(), engines=Engines(), perception=Perception(),
                        context=TurnContext.create(project.root, 'Edit the clip mix'))


@pytest.fixture
def timeline(tmp_path):
    left = tmp_path / 'left.wav'
    right = tmp_path / 'right.wav'
    sf.write(left, np.tile([.25, 0], (2 * SR, 1)), SR, subtype='FLOAT')
    sf.write(right, np.tile([0, .25], (2 * SR, 1)), SR, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', left)
    right_id = project.import_asset(right).sample_id
    with closing(executor(project)) as tool:
        a = tool.project.add_clip(project.original_sample_id, position=0, gain=.8).clip_id
        b = tool.project.add_clip(right_id, position=2).clip_id
        yield tool, a, b


def automation(tool, clip_id, points):
    return tool.project.set_clip_automation(clip_id, 'gain', points)


def crossfade(tool, a, b, duration):
    return tool.project.set_crossfade(a, b, duration)


def inspect(tool):
    return tool.project.snapshot()['playlist']


def render(tool):
    record = rendered_mix(tool)
    samples, sr = sf.read(record['path'], dtype='float32', always_2d=True)
    assert sr == SR
    return record['render_id'], samples


def test_export_cache_and_reopen(timeline):
    tool, a, b = timeline
    tool.project.update_clip(b, position=1.75)
    plain_id, plain = render(tool)
    np.testing.assert_allclose(plain[90000], [.2, .25])

    automation(tool, a, POINTS)
    gain_id, gain = render(tool)
    assert gain_id != plain_id
    np.testing.assert_allclose(gain[90000], [.1, .25])
    crossfade(tool, a, b, .25)
    mixed_id, mixed = render(tool)
    assert mixed_id != gain_id
    report = call(tool, 'workflow_finish', render_id=mixed_id)
    exported, sr = sf.read(report['output_path'], dtype='float32', always_2d=True)
    assert sf.info(report['output_path']).subtype == 'FLOAT'
    assert sr == SR and exported.shape == (180000, 2)
    np.testing.assert_array_equal(exported, mixed)
    # Check every overlapping frame, including the exact endpoints.
    phase = np.linspace(0, np.pi / 2, 12000)
    expected = np.column_stack([.1 * np.cos(phase), .25 * np.sin(phase)])
    np.testing.assert_allclose(exported[84000:96000], expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(exported[[83999, 96000]], [gain[83999], [0, .25]])

    automation(tool, a, POINTS)
    crossfade(tool, a, b, .25)
    assert rendered_mix(tool)['render_id'] == mixed_id
    automation(tool, a, [{'time': 0, 'value': .25}])
    changed_id, changed = render(tool)
    assert changed_id != mixed_id
    np.testing.assert_allclose(changed[84000:96000, 0], mixed[84000:96000, 0] * .5, atol=1e-7)
    np.testing.assert_array_equal(changed[:, 1], mixed[:, 1])
    automation(tool, a, POINTS)
    saved = inspect(tool)
    assert saved['clips'][a]['gain_automation'] == POINTS
    assert saved['crossfades'] == [dict(out_clip_id=a, in_clip_id=b,
                                        duration_seconds=.25, curve='equal_power')]
    with closing(executor(Project(tool.project.root))) as reopened:
        assert inspect(reopened) == saved
        fresh_id, fresh = render(reopened)
        assert fresh_id != mixed_id
        np.testing.assert_array_equal(fresh, exported)
        crossfade(reopened, a, b, None)
        assert inspect(reopened)['clips'][a]['gain_automation'] == POINTS
        cleared_id, cleared = render(reopened)
        assert cleared_id != fresh_id
        np.testing.assert_array_equal(cleared, gain)
        automation(reopened, a, [])
        _, reset = render(reopened)
        np.testing.assert_array_equal(reset, plain)
        automation(reopened, a, POINTS)
        crossfade(reopened, a, b, .25)
        assert inspect(reopened) == saved


def test_instance_gain_after_move_trim_and_speed_change(timeline):
    tool, a, b = timeline
    tool.project.remove_clip(b)
    sibling = tool.project.add_clip(tool.project.original_sample_id, position=3).clip_id
    points = [{'time': .125, 'value': .25}, {'time': .75, 'value': 1.25}]
    automation(tool, a, points)
    tool.project.update_clip(a, position=.5, source_offset=.25, source_end=1.25)
    state = inspect(tool)
    assert state['clips'][a]['gain_automation'] == points
    assert not state['clips'][sibling].get('gain_automation')
    _, audio = render(tool)
    np.testing.assert_array_equal(audio[:24000], 0)
    relative_seconds = np.arange(SR) / SR
    curve = np.interp(relative_seconds, [.125, .75], [.25, 1.25])
    np.testing.assert_allclose(audio[24000:72000, 0], .2 * curve, atol=1e-7)
    np.testing.assert_array_equal(audio[3 * SR:, 0], .25)

    tool.project.update_clip(a, playback_rate=2)
    _, fast = render(tool)
    assert inspect(tool)['clips'][a]['gain_automation'] == points
    automation(tool, a, [])
    _, fast_without_gain = render(tool)
    # Compare against the actual static tempo output (including FFmpeg transients).
    np.testing.assert_allclose(fast[24000:48000], fast_without_gain[24000:48000]
                               * curve[:24000, None], atol=1e-7)
    np.testing.assert_array_equal(fast[48000:3 * SR], 0)


def test_transition_conflicts_are_atomic_and_disjoint_transitions_work(timeline):
    tool, a, b = timeline
    original = inspect(tool)
    with pytest.raises(ValueError):
        crossfade(tool, a, b, .25)  # Adjacent without overlap.
    assert inspect(tool) == original
    tool.project.update_clip(b, position=1.75)
    crossfade(tool, a, b, .25)
    c = tool.project.add_clip(tool.project.original_sample_id, position=1.875).clip_id
    saved = inspect(tool)
    project_file = tool.project.root / 'project.json'
    saved_bytes = project_file.read_bytes()
    for out_id, in_id, duration in [(a, b, .1), (a, a, .25), (b, a, .25),
                                     (a, c, .125), (b, c, 1.875)]:
        with pytest.raises(ValueError):
            crossfade(tool, out_id, in_id, duration)
        assert inspect(tool) == saved and project_file.read_bytes() == saved_bytes
    for properties in [{'position': .5}, {'source_end': 1.5}, {'playback_rate': 2}]:
        with pytest.raises(ValueError):
            tool.project.update_clip(a, **properties)
        assert inspect(tool) == saved and project_file.read_bytes() == saved_bytes

    # C starts inside A -> B and is not a member of that transition.
    _, three_clips = render(tool)
    theta = np.pi * 6000 / (2 * 11999)
    np.testing.assert_allclose(three_clips[90000], [.25 + .2 * np.cos(theta), .25 * np.sin(theta)])

    tool.project.update_clip(c, position=3.5)
    crossfade(tool, b, c, .25)
    pairs = inspect(tool)['crossfades']
    assert {(p['out_clip_id'], p['in_clip_id']) for p in pairs} == {(a, b), (b, c)}
    _, chained = render(tool)
    np.testing.assert_allclose(chained[[84000, 95999, 168000, 179999]],
                               [[.2, 0], [0, .25], [0, .25], [.25, 0]], atol=1e-7)
    replacements = tool.project.replace_clip(a, [tool.project.original_sample_id])
    assert inspect(tool)['crossfades'] == [p for p in pairs if p['out_clip_id'] == b]
    tool.project.remove_clip(c)
    assert not inspect(tool).get('crossfades')
    crossfade(tool, replacements[0].clip_id, b, .25)
    tool.project.update_clip(b, source_id=tool.project.original_sample_id)
    assert not inspect(tool).get('crossfades')


def test_one_frame_overlap_is_rejected_and_two_frame_overlap_fades(timeline):
    tool, a, b = timeline
    tool.project.update_clip(b, position=2 - 1 / SR)
    original = inspect(tool)
    with pytest.raises(ValueError):
        crossfade(tool, a, b, 1 / SR)
    assert inspect(tool) == original
    # The timeline rounds each position and duration separately.
    tool.project.update_clip(a, position=.6 / SR, source_end=2 - .4 / SR)
    crossfade(tool, a, b, 2.4 / SR)
    _, audio = render(tool)
    np.testing.assert_allclose(audio[[95998, 95999, 96000, 96001]],
                               [[.2, 0], [.2, 0], [0, .25], [0, .25]], atol=1e-7)


@pytest.mark.parametrize('times,values', [
    ([0, 0], [1, 2]), ([1, 0], [1, 2]), ([-.1], [1]), ([0], [-1]),
    ([float('inf')], [1]), ([0], [float('nan')]),
])
def test_invalid_automation_preserves_previous_points(timeline, times, values):
    tool, a, _ = timeline
    automation(tool, a, POINTS)
    before = inspect(tool)
    invalid = [{'time': t, 'value': v} for t, v in zip(times, values)]
    with pytest.raises(ValueError):
        automation(tool, a, invalid)
    assert inspect(tool) == before


def test_open_project_without_clip_dsp_fields(timeline):
    tool, a, _ = timeline
    path = tool.project.root / 'project.json'
    state = json.loads(path.read_text())
    state['playlist'].pop('crossfades', None)
    for clip in state['playlist']['clips'].values():
        clip.pop('gain_automation', None)
    path.write_text(json.dumps(state))
    with closing(executor(Project(tool.project.root))) as legacy:
        _, original = render(legacy)
        np.testing.assert_allclose(original[0], [.2, 0])
        np.testing.assert_array_equal(original[2 * SR], [0, .25])
        automation(legacy, a, POINTS)
        assert inspect(legacy)['clips'][a]['gain_automation'] == POINTS


def test_clip_edits_stay_in_the_bound_project(timeline):
    tool, a, b = timeline
    tool.project.update_clip(b, position=1.75)
    config = tool.config
    profile = build_profile(Path('/sdk'), 'test', config)
    permissions = next(row for row in profile[1:] if row['id'] == 'session-control')['config']['loop']
    assert all('run_python' in permissions[key] for key in ('routerTools', 'workerTools'))
    router = ToolRouter(config)
    router.attach(tool, root_id='root', generation=1)
    parent = dict(root_id='root', generation=1, agent_id='root')
    child = parent | dict(agent_id='child', call_id='edit')
    source = tool.project.original_sample_id
    def edit_code(out_clip, in_clip):
        return (f"project.set_clip_automation({out_clip!r}, 'gain', {POINTS!r})\n"
                f"project.set_crossfade({out_clip!r}, {in_clip!r}, .25)")
    try:
        router.worker('open', **child, task='Prepare audio', input_ids=[source],
                      constraints=[], acceptance_criteria=[])
        before = inspect(tool)
        first, second = router.call('run_python', {'code':
            f"result = [project.add_clip({source!r}, position=p).clip_id for p in (0,1.75)]"}, **child)['result']
        private = router.call('run_python', {'code': edit_code(first, second) +
            "\nresult = project.playlist.snapshot()"}, **child)['result']
        assert private['clips'][first]['gain_automation'] == POINTS
        assert private['crossfades'][0]['in_clip_id'] == second
        assert inspect(tool) == before
        router.call('run_python', {'code': edit_code(a, b)}, **parent)
        saved = inspect(tool)
        assert saved['clips'][a]['gain_automation'] == POINTS
        assert saved['crossfades'][0]['in_clip_id'] == b
    finally:
        router.detach()
