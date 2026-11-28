"""The DSH worker should see MOSS diarization only when its model and plugin are enabled."""
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from speech_agent.configuration.loader import load_settings
from speech_agent.dsh.profile import build_profile
from speech_agent.execution.catalogue import described_tools


@pytest.mark.parametrize(('engines', 'plugin_enabled', 'available'), [
    (['moss_transcribe'], True, True),
    ([], True, False),
    (['moss_transcribe'], False, False),
])
def test_worker_moss_transcribe_availability(engines, plugin_enabled, available):
    config = {
        'model_services': {'enabled': engines},
        'plugins': {'moss-transcribe': {'enabled': plugin_enabled}},
        'dsh': {}, 'qwen': {},
        'loop': load_settings(required_engines=())['loop'] | {'max_steps': 2},
    }
    catalog = {tool['name']: tool for tool in described_tools(config)}
    patches = build_profile(Path('/sdk'), 'router', config)
    rows = {row['id']: row for row in patches[1:]}
    control = rows['session-control']
    loop = control['config']['loop']

    assert ('moss_transcribe' in catalog) is available
    assert ('moss_transcribe' in loop['workerTools']) is available
    assert ('speech-moss-transcribe' in rows) is available
    assert ('mossTranscribeReady' in control['inject']) is available
    assert 'moss_transcribe' not in loop['routerTools']
    assert 'omni_transcribe' not in catalog
    assert 'omni_transcribe' not in loop['workerTools']
    assert 'ask_listener_experts' in loop['workerTools']
    if available:
        assert rows['speech-moss-transcribe']['config']['toolNames'] == ['moss_transcribe']
        tool = catalog['moss_transcribe']
        assert tool['plugin'] == 'moss-transcribe'
        schema = Draft202012Validator(tool['input_schema'])
        assert schema.is_valid({'sample_id': 's'})
        assert schema.is_valid({'render_id': 'r'})
        assert not schema.is_valid({})
        assert not schema.is_valid({'sample_id': 's', 'render_id': 'r'})
        assert not schema.is_valid({'sample_id': 's', 'start_seconds': 1})
