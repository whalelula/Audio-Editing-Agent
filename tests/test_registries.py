"""A new model must travel through the public generic paths without branches."""
import json
import subprocess
import sys

import pytest


def test_registered_model_config_install_and_worker(monkeypatch, tmp_path):
    from speech_agent.models.registry import ModelSpec, InstallationSpec, MODELS, register_model
    from speech_agent.configuration.loader import load_settings
    from speech_agent.installation import installation_models
    from speech_agent.models.worker import execute_request

    class Runtime:
        def __init__(self, config):
            self.config = config
        def transform(self, request):
            return {'value': self.config['label'] + request['text']}

    monkeypatch.setattr('speech_agent.models.registry.MODELS', MODELS.copy())
    register_model(ModelSpec(
        name='test_model', runtime=Runtime, operation='transform', port=19999,
        arguments=frozenset({'text'}), field_types={'label': 'text'},
        defaults={'label': 'registered:'}, installation=InstallationSpec(
            source='test_model', python='test_model', packages='dependencies/environments/test_model.lock',
            conda='dependencies/environments/test_model.conda.lock', module='test_model'),
    ))
    path = tmp_path / 'config.json'
    assert load_settings(required_engines=())['test_model']['label'] == 'registered:'
    path.write_text(json.dumps({'model_services': {'enabled': ['test_model']},
                                'test_model': {'label': 'custom:'}}))
    config = load_settings(path, required_engines=())
    assert config['test_model']['label'] == 'custom:'
    assert [spec.name for spec in installation_models(config)] == ['test_model']
    assert installation_models(config, base_only=True) == ()
    runtime, result = execute_request('test_model', {'op': 'transform', 'config': config['test_model'], 'text': 'ok'})
    assert result == {'value': 'custom:ok'}
    assert execute_request('test_model', {'op': 'transform', 'text': 'again'}, runtime)[1] == {'value': 'custom:again'}
    path.write_text(json.dumps({'test_model': {'unknown': 'bad'}}))
    with pytest.raises(ValueError, match='test_model.unknown'):
        load_settings(path, required_engines=())


def test_registry_metadata_is_lightweight():
    code = '''import sys
from speech_agent.models.registry import MODELS
from speech_agent.execution.registry import TOOLS
from speech_agent.configuration.schema import validate_shape
validate_shape({'model_services': {'enabled': list(MODELS)}})
assert TOOLS
assert not any(name in sys.modules for name in ('torch', 'numpy', 'soundfile', 'scipy'))
'''
    subprocess.run([sys.executable, '-c', code], check=True)


def test_tool_spec_controls_schema_handler_and_model(monkeypatch, tmp_path):
    from dataclasses import replace
    import numpy as np
    import soundfile as sf
    from speech_agent.audio import Project
    from speech_agent.execution import TurnContext
    from speech_agent.execution.registry import TOOLS, CONTRACTS
    from speech_agent.execution.catalogue import selected_tools
    from speech_agent.execution.tools import ToolExecutor

    spec = TOOLS['run_python']
    assert CONTRACTS[spec.name]['input_schema'] is spec.schema
    assert CONTRACTS[spec.name]['plugin'] == spec.domain
    monkeypatch.setitem(TOOLS, spec.name, replace(spec, model='auk', handler='_probe'))
    assert spec.name not in selected_tools({'model_services': {'enabled': []}})
    assert spec.name in selected_tools({'model_services': {'enabled': ['auk']}})
    monkeypatch.setattr(ToolExecutor, '_probe', lambda self, code: {'dispatched': True}, raising=False)
    source = tmp_path/'source.wav'
    sf.write(source, np.zeros(80), 8000)
    project = Project.create(tmp_path/'project', source)
    executor = ToolExecutor(project, {'model_services': {'enabled': ['auk']}},
                            engines=object(), perception=object(),
                            context=TurnContext.create(project.root, 'Inspect audio'))
    assert executor.call(spec.name, {'code': 'pass'}) == {'dispatched': True}
    with pytest.raises(ValueError, match='Invalid run_python arguments'):
        executor.call(spec.name, {'unknown': 1})


def test_registered_runtime_uses_jsonl_worker_protocol(tmp_path):
    from pathlib import Path
    from textwrap import dedent
    import os

    (tmp_path/'sample_runtime.py').write_text(dedent('''
        class Runtime:
            def __init__(self, config):
                print('model startup output must not pollute protocol')
                self.prefix = config['prefix']
            def transform(self, request):
                return {'text': self.prefix + request['text']}
    '''))
    launcher = tmp_path/'launch.py'
    launcher.write_text(dedent('''
        from speech_agent.models.registry import ModelSpec, InstallationSpec, register_model
        register_model(ModelSpec(
            name='protocol_test', runtime='sample_runtime:Runtime', operation='transform',
            port=19998, arguments=frozenset({'text'}), field_types={'prefix': 'text'},
            defaults={'prefix': 'test:'},
            installation=InstallationSpec('protocol_test', 'protocol_test', '', '', 'sample_runtime'),
        ))
        from speech_agent.models.worker import main
        main()
    '''))
    requests = [
        {'id': 'load', 'op': 'load', 'config': {'prefix': 'live:'}},
        {'id': 'run', 'op': 'transform', 'text': 'worker'},
    ]
    result = subprocess.run([sys.executable, str(launcher), 'protocol_test'],
                            input=''.join(json.dumps(request)+'\n' for request in requests),
                            env={**os.environ, 'PYTHONPATH': str(Path(__file__).parents[1])},
                            capture_output=True, text=True, check=True, timeout=10)
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        {'id': 'load', 'ok': True, 'result': {'loaded': True}},
        {'id': 'run', 'ok': True, 'result': {'text': 'live:worker'}},
    ]
    assert 'startup output' in result.stderr
