from pathlib import Path

import pytest

from speech_agent.configuration.loader import load_settings, validate_settings
from speech_agent.execution.catalogue import described_tools, required_engines
from speech_agent.dsh.task_context import skill_options

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('profile,engines,core', [
    ('speech', {'sam', 'auk'}, 'using-sound-editing-superpowers'),
    ('all-audio', {'sam', 'auk', 'stable_audio', 'ace_step'}, 'using-sound-editing-superpowers'),
])
def test_profile_selects_effective_tools_and_core(profile, engines, core):
    config = load_settings(ROOT/'config/profiles'/f'{profile}.json')
    assert set(required_engines(config)) == engines
    tools = {t['name'] for t in described_tools(config)}
    assert {'sam-separation-tool', 'AuK-edit-tool', 'AuK-generate-tool',
            'workflow_finish', 'omni_listen', 'mixing_render', 'dsp_apply'} <= tools
    assert ('ACEStep-edit-tool' in tools) == ('ace_step' in engines)
    assert ('StableAudio-edit-tool' in tools) == ('stable_audio' in engines)
    name, directories = skill_options(config)
    assert name == core
    assert len(directories) == 1
    root = Path(directories[0])
    assert (root/'SKILL.md').is_file() or (root/core/'SKILL.md').is_file()


def test_default_load_exposes_all_modalities_with_the_shared_bundle():
    config = load_settings()
    assert set(required_engines(config)) == {'sam', 'auk', 'stable_audio', 'ace_step'}
    tools = {t['name'] for t in described_tools(config)}
    assert {'AuK-edit-tool', 'AuK-generate-tool', 'StableAudio-edit-tool',
            'StableAudio-generate-tool', 'ACEStep-edit-tool', 'ACEStep-generate-tool',
            'sam-separation-tool', 'ACEStep-separate-tool'} <= tools
    assert skill_options(config)[0] == 'using-sound-editing-superpowers'


@pytest.mark.parametrize('options', [{'enabled': 'yes'}, {'max_parallel': 0},
                                    {'max_parallel': True}, {'max_parallel': 1.2}])
def test_subagent_configuration_rejects_invalid_values(options):
    with pytest.raises(ValueError, match='subagents'):
        validate_settings({'dsh': {'subagents': options}})


def test_subagents_can_be_disabled_explicitly():
    validate_settings({'dsh': {'subagents': {'enabled': False, 'max_parallel': 2}}})
