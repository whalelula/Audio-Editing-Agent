"""ACE worker isolation precedes model imports and preserves inherited CUDA indexing."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize('device,visible,expected', [
    ('cuda:7', None, '7'), ('cuda', None, '0'),
    ('cuda:1', '3,7', '7'), ('cuda:0', '7,3', '7'),
    ('cuda', 'GPU-aaaa,GPU-bbbb', 'GPU-aaaa'),
    ('cuda:1', 'GPU-aaaa,GPU-bbbb', 'GPU-bbbb'),
    ('cuda:0', 'MIG-GPU-aaaa/1/0', 'MIG-GPU-aaaa/1/0'),
])
def test_selects_only_the_configured_logical_device(device, visible, expected):
    from speech_agent.models.ace_step.device import isolate_cuda_device
    env = {'UNCHANGED': 'yes'}
    if visible is not None: env['CUDA_VISIBLE_DEVICES'] = visible
    original = dict(env)
    isolated = isolate_cuda_device(device, env)
    assert isolated['CUDA_VISIBLE_DEVICES'] == expected
    assert isolated['UNCHANGED'] == 'yes'
    assert env == original


@pytest.mark.parametrize('device,visible', [
    ('cuda:2', '3,7'), ('cuda:7', '7'), ('cuda:0', ''), ('cuda:0', '-1'),
    ('cuda:0', '0,,7'), ('cuda:0', '0,-1,7'), ('cuda:0', '7,7'),
    ('cuda:-1', None), ('cpu', None), ('cuda:x', None),
])
def test_invalid_or_hidden_devices_fail_instead_of_using_a_different_gpu(device, visible):
    from speech_agent.models.ace_step.device import isolate_cuda_device
    env = {} if visible is None else {'CUDA_VISIBLE_DEVICES': visible}
    with pytest.raises(ValueError): isolate_cuda_device(device, env)


@pytest.mark.parametrize('device,visible,expected', [('cuda:7', None, '7'), ('cuda:1', '3,7', '7')])
def test_real_worker_isolates_before_runtime_import_and_new_threads(tmp_path, device, visible, expected):
    # Replace only the heavyweight runtime import inside an actual JSONL worker.
    # The loader observes visibility at import time, before its constructor runs.
    (tmp_path / 'sitecustomize.py').write_text('''
import importlib.abc, importlib.util, os, sys, threading
class Loader(importlib.abc.Loader):
    def create_module(self, spec): return None
    def exec_module(self, module):
        imported_visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
        class Runtime:
            def __init__(self, config): self.config = config
            def generate(self, request):
                seen = []
                thread = threading.Thread(target=lambda: seen.append(os.environ.get('CUDA_VISIBLE_DEVICES')))
                thread.start(); thread.join()
                return {'import_visibility': imported_visibility, 'thread_visibility': seen[0],
                        'device': self.config['device']}
        module.AceRuntime = Runtime
class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'speech_agent.models.ace_step.runtime':
            return importlib.util.spec_from_loader(fullname, Loader())
sys.meta_path.insert(0, Finder())
''')
    root = Path(__file__).parents[1]
    env = os.environ.copy()
    env['PYTHONPATH'] = str(tmp_path) + os.pathsep + str(root)
    if visible is None: env.pop('CUDA_VISIBLE_DEVICES', None)
    else: env['CUDA_VISIBLE_DEVICES'] = visible
    request = {'id': 'device-check', 'op': 'generate', 'config': {'device': device}}
    completed = subprocess.run([sys.executable, str(root / 'speech_agent/models/worker.py'), 'ace_step'],
        input=json.dumps(request) + '\n', capture_output=True, text=True, env=env, timeout=10, check=True)
    response = json.loads(completed.stdout)
    assert response['ok'], completed.stderr
    assert response['result'] == {'import_visibility': expected, 'thread_visibility': expected, 'device': 'cuda:0'}
