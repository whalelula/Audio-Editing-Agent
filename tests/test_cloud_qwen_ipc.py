import json
import os
from pathlib import Path
import socket
import uuid

import pytest

from deployment.services import node


def test_qwen_ipc_stays_private_with_a_long_job_directory(tmp_path, monkeypatch):
    root=tmp_path/('long-job-directory-'*8)/'node-0'
    root.mkdir(parents=True,mode=0o700)
    monkeypatch.chdir(root)
    cfg={'qwen':{'ipc_directory':'tmp/qwen-ipc'}}
    assert hasattr(node,'qwen_runtime_environment'), 'Qwen needs an explicit short IPC environment'
    env=node.qwen_runtime_environment(cfg,{'TMPDIR':str(root/'tmp')},root)
    assert env['TMPDIR']==str(root/'tmp')
    base=env['VLLM_RPC_BASE_PATH']
    assert not Path(base).is_absolute()
    target=Path(base)/str(uuid.uuid4())
    assert target.resolve().is_relative_to(root)
    assert Path(base).stat().st_mode&0o777==0o700
    # Actual Linux socket address limit is independent of the absolute cwd length.
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
        server.bind(str(target));server.listen(1)
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
            client.connect(str(target))
            accepted,_=server.accept()
            with accepted:
                client.sendall(b'private-ipc')
                assert accepted.recv(32)==b'private-ipc'


@pytest.mark.parametrize('value',['/tmp/shared','../outside','tmp/'+('x'*80)])
def test_qwen_ipc_rejects_escaping_or_too_long_paths(tmp_path,value):
    assert hasattr(node,'qwen_runtime_environment'), 'Qwen needs an explicit short IPC environment'
    with pytest.raises(ValueError,match='IPC'):
        node.qwen_runtime_environment({'qwen':{'ipc_directory':value}}, {},tmp_path)


def test_qwen_ipc_rejects_redirected_directory(tmp_path):
    root=tmp_path/'private';root.mkdir()
    other=tmp_path/'collected';other.mkdir()
    (root/'ipc').symlink_to(other,target_is_directory=True)
    assert hasattr(node,'qwen_runtime_environment'), 'Qwen needs an explicit short IPC environment'
    with pytest.raises(ValueError,match='IPC'):
        node.qwen_runtime_environment({'qwen':{'ipc_directory':'ipc'}},{},root)


def test_cloud_example_defines_short_qwen_ipc_directory():
    config=json.loads((Path(__file__).resolve().parents[1]/'config/cloud.example.json').read_text())
    assert config['qwen'].get('ipc_directory')=='tmp/qwen-ipc'
