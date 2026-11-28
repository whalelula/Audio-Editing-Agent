"""Stable Audio installs a pinned CUDA stack without borrowing another model env."""
import json
from pathlib import Path
import sys
import pytest

from test_conda_environment import installed_launcher
from speech_agent.installation import read_installation

import speech_agent.installation.checks as install


def test_installation_allows_uninstalled_stable_audio(tmp_path):
    root, runtime, _, _ = installed_launcher(tmp_path)
    facts = json.loads((runtime / 'installation.json').read_text())
    facts['engines'].pop('stable_audio', None)
    (runtime / 'installation.json').write_text(json.dumps(facts))
    assert 'stable_audio' not in read_installation(runtime, root)['engines']


def test_stable_audio_source_must_match_pinned_runtime(tmp_path):
    root, runtime, _, _ = installed_launcher(tmp_path)
    facts = json.loads((runtime / 'installation.json').read_text())
    facts['engines']['stable_audio'] = {'python': '/managed/stable/bin/python', 'repo': '/another/source'}
    (runtime / 'installation.json').write_text(json.dumps(facts))
    with pytest.raises(ValueError, match='stable_audio'):
        read_installation(runtime, root)


def test_pinned_wheel_rejects_another_cuda_build(tmp_path, monkeypatch):
    req = tmp_path / 'stable_audio.lock'
    req.write_text('torch @ https://download.pytorch.org/whl/cu126/torch-2.7.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl\n')
    versions = {'torch': {'version': '2.7.1+cu118', 'direct': {'url': 'https://download.pytorch.org/whl/cu118/torch.whl'}}}
    monkeypatch.setattr(install, 'output', lambda *a, **kw: json.dumps(versions))
    with pytest.raises(RuntimeError, match='torch'):
        install.check_packages('/python', req)
