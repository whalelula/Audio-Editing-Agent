from pathlib import Path

import pytest

from speech_agent.configuration import loader
from speech_agent.configuration.loader import load_settings, validate_settings
from speech_agent.execution.catalogue import loop_tools, required_engines

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('profile,engines', [
    ('speech', {'sam', 'auk'}),
    ('all-audio', {'sam', 'auk', 'stable_audio', 'ace_step'}),
])
def test_profile_selects_effective_role_tools(profile, engines):
    config = load_settings(ROOT/'config/profiles'/f'{profile}.json')
    assert set(required_engines(config)) == engines
    router, worker = (set(loop_tools(config, role)) for role in ('router', 'worker'))
    assert {'workflow_finish', 'run_python', 'delegate_audio_edit'} <= router
    assert {'sam-separation-tool', 'AuK-edit-tool', 'AuK-generate-tool'} <= worker
    assert 'workflow_finish' not in worker and 'AuK-edit-tool' not in router
    assert ('ACEStep-edit-tool' in worker) == ('ace_step' in engines)
    assert ('StableAudio-edit-tool' in worker) == ('stable_audio' in engines)


def test_default_load_exposes_all_modalities_to_the_worker(tmp_path, monkeypatch):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/default.json').write_bytes((ROOT/'config/default.json').read_bytes())
    (tmp_path/'resources').symlink_to(ROOT/'resources', target_is_directory=True)
    monkeypatch.setattr(loader, 'V1', tmp_path)
    config = load_settings()
    assert set(required_engines(config)) == {'sam', 'auk', 'stable_audio', 'ace_step', 'moss_transcribe'}
    tools = set(loop_tools(config, 'worker'))
    assert {'AuK-edit-tool', 'AuK-generate-tool', 'StableAudio-edit-tool',
            'StableAudio-generate-tool', 'ACEStep-edit-tool', 'ACEStep-generate-tool',
            'sam-separation-tool', 'ACEStep-separate-tool'} <= tools


@pytest.mark.parametrize('name', ['workflow_finish', 'workflow_stop'])
def test_worker_configuration_rejects_root_workflow_tools(name):
    with pytest.raises(ValueError, match='loop.worker_tools'):
        validate_settings({'loop': {'worker_tools': [name]}})
