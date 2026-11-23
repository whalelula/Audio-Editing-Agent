"""Configuration must control both the advertised and executable capabilities."""
import speech_agent.installation.runtime as runtime_checks
from harness_helpers import UnboundToolEndpoint
import json

import pytest
from fastapi.testclient import TestClient

from speech_agent.configuration.loader import validate_settings
from speech_agent.interfaces.http import create_app
from test_service import service


def catalog(service):
    with TestClient(create_app(UnboundToolEndpoint(service), 'test-token')) as client:
        response = client.get('/tools', headers={'Authorization': 'Bearer test-token'})
        assert response.status_code == 200
        return {tool['name']: tool for tool in response.json()}


def test_disabled_plugin_is_hidden_and_cannot_be_called(service):
    service.config['plugins'] = {'editing': {'enabled': False}}
    assert 'AuK-edit-tool' not in catalog(service)
    with pytest.raises(ValueError, match='disabled'):
        service.call('AuK-edit-tool', {'sample_id': service.project.original_sample_id,
                                     'instruction': 'Say goodbye'})
    assert not service.engines.calls


def test_tool_selection_and_model_selection_intersect(service):
    service.config.update(model_services={'enabled': ['ace_step']}, plugins={
        'generation': {'tools': ['AuK-generate-tool', 'ACEStep-generate-tool']},
        'editing': {'enabled': False}, 'separation': {'tools': []},
        'omni-lens': {'enabled': False},
    })
    assert set(catalog(service)) == {
        'ACEStep-generate-tool', 'playing_inspect', 'playing_add', 'playing_update',
        'playing_remove', 'playing_replace', 'mixing_render', 'workflow_finish', 'workflow_stop', 'dsp_apply', 'dsp_midi_summary', 'dsp_midi_query', 'dsp_midi_compare', 'dsp_transients', 'dsp_envelope', 'YuE2-match-crop-tool',
    }
    with pytest.raises(ValueError, match='disabled'):
        service.call('omni_listen', {'sample_id': service.project.original_sample_id,
                                   'question': 'What is audible?'})


@pytest.mark.parametrize('plugins', [
    {'editting': {'enabled': True}},
    {'editing': {'enable': True}},
    {'editing': {'enabled': 'false'}},
    {'editing': {'tools': ['not-a-tool']}},
    {'editing': {'tools': ['playing_add']}},
    {'editing': {'tools': ['AuK-edit-tool', 'AuK-edit-tool']}},
])
def test_invalid_plugin_configuration_is_not_silently_ignored(plugins):
    with pytest.raises(ValueError, match='plugins'):
        validate_settings({'plugins': plugins})


def test_external_descriptions_reach_catalog_without_changing_parameter_types(service, tmp_path):
    descriptions = tmp_path / 'tools.json'
    descriptions.write_text(json.dumps({'AuK-edit-tool': {
        'description': 'Custom speech editing description.',
        'parameter_descriptions': {'/properties/instruction': 'Exact requested change.'},
    }}))
    service.config['plugins'] = {'editing': {
        'tools': ['AuK-edit-tool'], 'tools_file': str(descriptions),
    }}
    tool = catalog(service)['AuK-edit-tool']
    assert tool['description'] == 'Custom speech editing description.'
    assert tool['input_schema']['properties']['instruction']['description'] == 'Exact requested change.'
    assert tool['input_schema']['properties']['instruction']['type'] == 'string'
    with pytest.raises(ValueError, match='Invalid AuK-edit-tool'):
        service.call('AuK-edit-tool', {'sample_id': service.project.original_sample_id, 'instruction': 12})


def test_preflight_checks_only_models_with_visible_tools(monkeypatch):
    from speech_agent.installation.runtime import check_model_services
    from speech_agent.models import remote
    checked = []
    monkeypatch.setattr(remote, 'check_service', lambda config, engine, **kw: checked.append(engine))
    check_model_services({'model_services': {'enabled': ['auk', 'ace_step']}, 'plugins': {
        'editing': {'enabled': False}, 'separation': {'enabled': False},
        'generation': {'tools': ['ACEStep-generate-tool']},
    }})
    assert checked == ['ace_step']


def test_missing_completion_tools_fail_before_creating_project(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import speech_agent.interfaces.cli as cli
    monkeypatch.setattr(cli, 'load_credentials', lambda cfg: {})
    monkeypatch.setattr(cli, 'verify_runtime', lambda cfg: None)
    monkeypatch.setattr(runtime_checks, 'check_model_services', lambda cfg: None)
    output = tmp_path/'project'
    with pytest.raises(ValueError, match='workflow_finish'):
        cli.run_task(SimpleNamespace(output_dir=output), {
            'deepseek': {}, 'plugins': {'workflow': {'enabled': False}},
        })
    assert not output.exists()
