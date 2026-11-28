"""Production subprocess startup must import real adapters before loading weights."""
import os
import sys

import pytest

from speech_agent.models.bootstrap import create_worker
from speech_agent.models.clients import EngineError


@pytest.mark.parametrize('engine, expected', [
    ('auk', 'Selected upstream AuK implementation'),
    ('ace_step', 'Missing or empty ACE-Step asset'),
    ('stable_audio', 'Stable Audio config path does not exist'),
    ('muscriptor', 'Missing or empty local MuScriptor checkpoint'),
])
def test_production_worker_reaches_real_adapter_validation(tmp_path, monkeypatch, engine, expected):
    repository = tmp_path/'external-model-repository'
    repository.mkdir()
    if engine == 'auk':
        # An external source package must win over speech_agent/models/auk.
        # Stop in its constructor so this startup test needs no Torch/weights.
        package = repository/'src/auk/infer'
        package.mkdir(parents=True)
        (package.parent/'__init__.py').write_text('')
        (package/'__init__.py').write_text('')
        (package/'infer_auk.py').write_text(
            "class AukInfer:\n"
            "    def __init__(self, **config):\n"
            "        raise ValueError('Selected upstream AuK implementation')\n")
    unrelated_cwd = tmp_path/'unrelated-working-directory'
    unrelated_cwd.mkdir()
    inherited_path = tmp_path/'inherited-python-path'
    inherited_path.mkdir()
    monkeypatch.chdir(unrelated_cwd)
    monkeypatch.setenv('PYTHONPATH', str(inherited_path))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    config = {
        'python': sys.executable, 'repo': str(repository), 'timeout': 10,
        'device': 'cuda:0', 'base_dir': str(tmp_path/'absent-ace-weights'),
        'common_dir': str(tmp_path/'absent-common'),
        'checkpoint_root': str(tmp_path/'runtime/ace_step/checkpoints'),
        'config': str(tmp_path/'absent-stable-config'),
        'checkpoint': 'unused', 'qwen_path': 'unused',
    }
    log = tmp_path/'worker.log'
    # Use the exact factory/command/environment used by the model daemon. Missing
    # assets stop real constructors after their PE/urllib imports, before any GPU work.
    with create_worker({engine: config}, engine, log) as worker:
        assert worker.cwd == str(repository)
        assert worker.env['PYTHONPATH'].split(os.pathsep) == [
            str(repository/'src'), str(repository), str(inherited_path),
        ]
        with pytest.raises(EngineError, match=expected):
            worker.request({'op': 'load', 'config': config})
    assert 'ModuleNotFoundError' not in log.read_text()
