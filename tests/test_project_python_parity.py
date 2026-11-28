"""A known stereo edit rendered from persisted, project-bound Python operations."""
from contextlib import closing

import numpy as np
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.configuration.loader import load_config
from speech_agent.execution import TurnContext
from speech_agent.execution.tools import ToolExecutor


def test_python_arranges_a_stereo_crossfade_with_clip_gain_automation(tmp_path):
    rate = 8000
    time = np.arange(2 * rate) / rate
    source = np.column_stack([.5 * np.sin(2 * np.pi * 73 * time),
                              .25 * np.cos(2 * np.pi * 109 * time)]).astype(np.float32)
    source_path = tmp_path / 'source.wav'
    sf.write(source_path, source, rate, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source_path)
    config = load_config()
    config['plugins']['python']['enabled'] = True
    turn = TurnContext.create(project.root, 'Crossfade two stereo excerpts')
    with closing(ToolExecutor(project, config, context=turn)) as tool:
        edit = tool.call('run_python', {'code': """
source = project.sample(project.original_sample_id)
rate = source.sample_rate
trimmed = source.data[rate//4:5*rate//4] * .625
sf.write('trimmed.wav', trimmed, rate, subtype='FLOAT')
candidate = project.import_asset('trimmed.wav')
first = project.add_clip(source.sample_id, source_end=1.)
second = project.add_clip(source.sample_id, position=.75, source_end=1.)
selected, unused = project.replace_clip(second.clip_id, [candidate.sample_id, source.sample_id])
project.remove_clip(unused.clip_id)
project.update_clip(first.clip_id, gain=project.clip(first.clip_id).gain*.5)
project.set_clip_automation(first.clip_id, 'gain', [{'time': 0., 'value': .25},
                                                   {'time': .75, 'value': 1.}])
project.set_crossfade(first.clip_id, selected.clip_id, .25)
result = [candidate.sample_id, first.clip_id, selected.clip_id]
"""})
    candidate_id, first_id, second_id = edit['result']
    reopened = Project(project.root)
    assert set(reopened.snapshot()['playlist']['clips']) == {first_id, second_id}
    np.testing.assert_array_equal(reopened.sample(candidate_id).data,
                                  source[rate//4:5*rate//4] * .625)
    np.testing.assert_array_equal(reopened.sample(reopened.original_sample_id).data, source)
    with closing(ToolExecutor(reopened, config, context=TurnContext.create(reopened.root, 'Deliver'))) as tool:
        mix = tool.call('run_python', {'code': "result = render_mix()['render_id']"})
        delivery = tool.call('workflow_finish', {'render_id': mix['result']})
    actual, output_rate = sf.read(delivery['output_path'], dtype='float32', always_2d=True)
    assert output_rate == rate

    # Compute each clip independently, then add the overlapping frames.
    first = source[:rate] * .5 * np.interp(time[:rate], [0., .75], [.25, 1.])[:, None]
    second = source[rate//4:5*rate//4].astype(np.float64) * .625
    overlap = rate // 4
    phase = np.linspace(0, np.pi / 2, overlap)[:, None]
    first[-overlap:] *= np.cos(phase)
    second[:overlap] *= np.sin(phase)
    expected = np.zeros((2 * rate - overlap, 2))
    expected[:rate] += first
    expected[rate-overlap:] += second
    np.testing.assert_allclose(actual, expected, rtol=0, atol=6e-8)
