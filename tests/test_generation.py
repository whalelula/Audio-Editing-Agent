"""Generation and editing have separate inputs but share AuK execution."""
from speech_agent.execution.operations import OperationLog
import numpy as np
import pytest
import soundfile as sf

from test_tts import tts


def test_generation_then_edit_preserves_roles_assets_and_shared_budget(tts, tmp_path):
    path = tmp_path / 'reference.wav'
    sf.write(path, np.ones(2400) * .2, 24000)
    reference = tts.project.import_asset(path)
    first = tts.call('AuK-generate-tool', {
        'instruction': 'Say Hello world in a calm voice', 'target_duration': 2., 'seed': 17,
    })
    second = tts.call('AuK-generate-tool', {
        'reference_sample_id': reference.sample_id, 'instruction': 'Say Good morning in the same voice',
    })
    third = tts.call('AuK-edit-tool', {
        'sample_id': first['sample_id'], 'instruction': 'Make the delivery happier',
    })
    assert [r['operation'] for r in (first, second, third)] == ['instruct_tts', 'zero_shot_tts', 'edit']
    requests = tts.engines.requests
    assert [r['source'] for r in requests] == [None, reference.file_path, tts.project.sample(first['sample_id']).file_path]
    assert requests[0]['target_duration'] == 2. and requests[0]['seed'] == 17
    assert OperationLog(tts.project.root).for_sample(second['sample_id'])['reference_sample_id'] == reference.sample_id
    assert OperationLog(tts.project.root).for_sample(third['sample_id'])['input_sample_id'] == first['sample_id']
    assert not tts.project.playlist.clips
    assert sum(tts.context.state['engine_attempts'].values()) == 3
    # Both tools share the existing engine budget; a new plugin must not reset it.
    tts.config['limits'] = {'max_engine_calls': 3}
    with pytest.raises(ValueError, match='budget'):
        tts.call('AuK-generate-tool', {'instruction': 'Say another sentence'})
    assert len(tts.engines.requests) == 3


@pytest.mark.parametrize('name,arguments', [
    ('AuK-edit-tool', {'instruction': 'Say hello'}),
    ('AuK-edit-tool', {'sample_id': 'source', 'reference_sample_id': 'ref', 'instruction': 'Say hello'}),
    ('AuK-edit-tool', {'sample_id': '', 'instruction': 'Say hello'}),
    ('AuK-generate-tool', {'sample_id': 'source', 'instruction': 'Say hello'}),
    ('AuK-generate-tool', {'reference_sample_id': '', 'instruction': 'Say hello'}),
    ('AuK-generate-tool', {'instruction': ''}),
    ('AuK-generate-tool', {'instruction': 'Say hello', 'target_duration': 0}),
])
def test_wrong_input_role_is_rejected_before_model_or_asset_changes(tts, name, arguments):
    before = tts.project.snapshot()
    with pytest.raises(ValueError, match='Invalid .* arguments'):
        tts.call(name, arguments)
    assert not tts.engines.requests
    assert tts.project.snapshot() == before


def test_old_combined_tool_is_not_a_generation_alias(tts):
    with pytest.raises(ValueError, match='Unknown tool: AuK-tool'):
        tts.call('AuK-tool', {'instruction': 'Say hello'})
    assert not tts.engines.requests
