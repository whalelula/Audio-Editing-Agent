"""Maintained validation uses registry cases and invocation-owned model services."""
from contextlib import contextmanager
from dataclasses import replace
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def validation_registry(monkeypatch, tmp_path):
    from speech_agent.models import registry, validation
    from speech_agent.models.registry import ValidationSpec
    calls = []
    states = {}
    def check(client, config, source, output):
        name = config['model_services']['enabled'][0]
        calls.append(('inference', name, source))
        path = output/'candidate.wav'
        sf.write(path, np.zeros((80, 1)), 8000, subtype='FLOAT')
        return {'result': {'audio_path': str(path)},
                'audio_checks': [validation.check_audio(path, sample_rate=8000, channels=1)]}
    specs = {name: replace(registry.MODELS['sam'], name=name,
                          validation=ValidationSpec(check)) for name in ('test_one', 'test_two')}
    monkeypatch.setattr(registry, 'MODELS', specs)
    @contextmanager
    def prepared(config, **kwargs):
        name = config['model_services']['enabled'][0]
        key = config['model_services']['state_dir']
        entry = states.get(key)
        owned = entry is None
        if owned:
            entry = states[key] = {'engine': name, 'loaded': True, 'phase': 'ready',
                                  'instance_id': name, 'pid': 12, 'worker_pid': 13, 'load_count': 1}
        calls.append(('enter', name, owned, config))
        try:
            yield {name: {**entry, 'owned': owned}}
        finally:
            calls.append(('exit', name, owned))
            if owned:
                entry.update(phase='stopped', loaded=False)
    monkeypatch.setattr(validation, 'prepared_model_services', prepared)
    monkeypatch.setattr(validation, 'service_status', lambda config, name: states[config['model_services']['state_dir']].copy())
    monkeypatch.setattr(validation, 'environment_record', lambda config: {'engines': list(config['model_services']['enabled'])})
    config = {'model_services': {'enabled': ['test_two'], 'state_dir': '/foreign/state'},
              'test_one': {'device': 'cuda:0', 'judge_device': 'cuda:1', 'service_url': 'http://127.0.0.1:18002'},
              'test_two': {'device': 'cuda:2', 'judge_device': 'cuda:3', 'service_url': 'http://127.0.0.1:18003'}}
    return validation, config, calls


def test_validation_selection_is_registry_driven_and_services_are_private(validation_registry, tmp_path):
    validation, config, calls = validation_registry
    before = json.dumps(config)
    result = validation.validate_models(config, output_dir=tmp_path/'default', device='cuda:5', output=io.StringIO())
    assert result['ok'] and list(result['results']) == ['test_two']
    assert json.dumps(config) == before
    for event in calls:
        if event[0] == 'enter':
            private = event[3]
            assert private['model_services']['state_dir'].startswith(str(tmp_path))
            assert private['test_two']['service_url'] != config['test_two']['service_url']
            assert private['test_two']['device'] == private['test_two']['judge_device'] == 'cuda:5'
    assert result['results']['test_two']['lifecycle']['owner_stopped']
    assert result['results']['test_two']['lifecycle']['borrower_preserved']
    calls.clear()
    all_models = validation.validate_models(config, engine='all', output_dir=tmp_path/'all', output=io.StringIO())
    assert all_models['ok'] and list(all_models['results']) == ['test_one', 'test_two']
    assert [event[1] for event in calls if event[0] == 'inference'] == ['test_one', 'test_two']


def test_failed_case_retains_report_and_cleans_owner(validation_registry, tmp_path, monkeypatch):
    from speech_agent.models import registry
    from speech_agent.models.registry import ValidationSpec
    validation, config, calls = validation_registry
    def fail(*args):
        raise RuntimeError('validation inference failed')
    monkeypatch.setitem(registry.MODELS, 'test_two', replace(registry.MODELS['test_two'], validation=ValidationSpec(fail)))
    target = tmp_path/'failed'
    result = validation.validate_models(config, output_dir=target, output=io.StringIO())
    assert not result['ok']
    assert result['results']['test_two']['status'] == 'failed'
    assert result['results']['test_two']['lifecycle']['owner_stopped']
    assert 'validation inference failed' in result['results']['test_two']['error']
    assert json.loads((target/'report.json').read_text()) == result
    assert calls[-1] == ('exit', 'test_two', True)


def test_validation_refuses_existing_diagnostics_and_missing_source_before_services(validation_registry, tmp_path, monkeypatch):
    from speech_agent.models import registry
    validation, config, calls = validation_registry
    existing = tmp_path/'existing'
    existing.mkdir()
    prior = existing/'report.json'
    prior.write_text('keep evidence')
    with pytest.raises(ValueError, match='empty'):
        validation.validate_models(config, output_dir=existing)
    assert prior.read_text() == 'keep evidence' and not calls
    spec = registry.MODELS['test_two']
    monkeypatch.setitem(registry.MODELS, 'test_two', replace(spec, validation=replace(spec.validation, requires_audio=True)))
    with pytest.raises(ValueError, match='--audio'):
        validation.validate_models(config, output_dir=tmp_path/'missing')
    assert not calls


def test_model_validate_cli_routes_selection_and_options(monkeypatch, tmp_path, capsys):
    from speech_agent.interfaces import cli
    from speech_agent.models import validation
    captured = []
    monkeypatch.setattr(cli, 'load_config', lambda path: {'marker': 'config'})
    monkeypatch.setattr(validation, 'validate_models', lambda config, **kwargs: captured.append((config, kwargs)) or {'ok': True})
    assert cli.main(['models', 'validate', '--engine', 'all', '--audio', str(tmp_path/'input.wav'),
                     '--device', 'cuda:5', '--output-dir', str(tmp_path/'results')]) == 0
    assert captured[0][1]['engine'] == 'all'
    assert captured[0][1]['audio'] == tmp_path/'input.wav'
    assert captured[0][1]['device'] == 'cuda:5'


def test_audio_validation_rejects_wrong_contract_and_nonfinite_values(tmp_path):
    from speech_agent.models.validation import check_audio
    path = tmp_path/'result.wav'
    sf.write(path, np.zeros((80, 2)), 8000, subtype='FLOAT')
    with pytest.raises(ValueError, match='channels'):
        check_audio(path, sample_rate=8000, channels=1)
    sf.write(path, np.full((80, 1), np.nan), 8000, subtype='FLOAT')
    with pytest.raises(ValueError, match='finite'):
        check_audio(path, sample_rate=8000, channels=1)


from test_model_bootstrap import daemons


def test_validation_cleans_private_daemon_and_preserves_existing_service(daemons, monkeypatch, tmp_path):
    from speech_agent.models import lifecycle, registry, validation
    from speech_agent.models.registry import ValidationSpec
    config, children = daemons
    foreign = lifecycle.start_service(config, 'sam')
    source = tmp_path/'input.wav'
    sf.write(source, np.zeros(80), 8000, subtype='FLOAT')
    def case(client, private, fixture, directory):
        reply = client.separate(str(fixture), 'speech', str(directory))
        path = directory/'output.wav'
        sf.write(path, np.zeros(80), 8000, subtype='FLOAT')
        return {'result': reply, 'audio_checks': [validation.check_audio(path, sample_rate=8000, channels=1)]}
    monkeypatch.setitem(registry.MODELS, 'sam', replace(registry.MODELS['sam'], validation=ValidationSpec(case, True)))
    monkeypatch.setattr(validation, 'environment_record', lambda config: {})
    report = validation.validate_models(config, audio=source, output_dir=tmp_path/'validation', output=io.StringIO())
    assert report['ok'] and report['results']['sam']['lifecycle']['owner_stopped']
    assert report['results']['sam']['lifecycle']['owner']['pid'] != foreign['pid']
    remaining = lifecycle.service_status(config, 'sam')
    assert remaining['pid'] == foreign['pid'] and remaining['loaded']
    assert len(children) == 2 and children[1].poll() is not None
