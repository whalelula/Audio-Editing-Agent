import os
from pathlib import Path

import pytest


def settings(tmp_path):
    work=tmp_path/'job';work.mkdir()
    config=work/'cloud.json';config.write_text('{}')
    return config,dict(runtime_root='.private-runtime',deployment_id='fixture',
                      persistent_root=str(tmp_path/'blob/deployment'))


def test_runtime_uses_job_directory_and_checks_writes_before_models(tmp_path,monkeypatch):
    from deployment.services.node import prepare_node_paths
    config,cfg=settings(tmp_path)
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
    paths=prepare_node_paths(cfg,1,config)
    expected=config.parent/'.private-runtime/fixture/node-1'
    assert paths['root']==expected
    for name in ['controls','cache','huggingface','temp','output','secrets']:
        assert paths[name].is_relative_to(expected) and paths[name].is_dir()
    assert paths['logs']==tmp_path/'blob/deployment/logs/node-1'
    assert paths['artifacts']==tmp_path/'blob/deployment/artifacts'
    report=paths['logs']/'startup-paths.json'
    assert report.is_file()
    import json
    evidence=json.loads(report.read_text())
    assert evidence['uid']==os.getuid()
    assert evidence['write_checks']['runtime'] is True
    assert evidence['write_checks']['persistent_logs'] is True
    assert evidence['write_checks']['persistent_artifacts'] is True


@pytest.mark.skipif(os.name!='posix',reason='POSIX ordinary-user permission regression')
@pytest.mark.parametrize('blocked',['runtime','persistent'])
def test_unwritable_parent_fails_with_target_before_startup(tmp_path,blocked):
    from deployment.services.node import prepare_node_paths
    if os.getuid()==0:pytest.skip('Requires the ordinary user used by cloud jobs')
    config,cfg=settings(tmp_path)
    denied=config.parent/'unwritable';denied.mkdir();denied.chmod(0o500)
    if blocked=='runtime':cfg['runtime_root']=str(denied/'runtime')
    else:cfg['persistent_root']=str(denied/'persistent')
    try:
        with pytest.raises(PermissionError,match='Startup directory is not writable') as error:
            prepare_node_paths(cfg,0,config)
        assert str(denied) in str(error.value)
    finally:
        denied.chmod(0o700)


def test_cloud_worker_uses_private_workdir_and_keeps_source_imports(tmp_path,monkeypatch):
    from speech_agent.models import bootstrap
    captured={}
    monkeypatch.setattr(bootstrap,'JsonlWorker',lambda command,**kw:captured.update(command=command,**kw))
    repo=tmp_path/'installed-source';private=tmp_path/'private';private.mkdir()
    bootstrap.create_worker({'sam':{'repo':str(repo),'python':'/installed/python'}},'sam',
                            private/'worker.log',cwd=private)
    assert captured['cwd']==str(private)
    assert str(repo) in captured['env']['PYTHONPATH']


@pytest.mark.parametrize('location',['outputs/private','logs/private','user_logs/private','azureml-logs/private','persistent','outside','contains_persistent','symlink','deployment_escape','nested_symlink'])
def test_private_runtime_rejects_artifact_collection_paths(tmp_path,location):
    from deployment.services.node import prepare_node_paths
    config,cfg=settings(tmp_path)
    if location=='persistent':cfg['runtime_root']=cfg['persistent_root']+'/private'
    elif location=='outside':cfg['runtime_root']=str(tmp_path/'outside')
    elif location=='contains_persistent':cfg['persistent_root']=str(config.parent/'.private-runtime/artifacts')
    elif location=='deployment_escape':cfg['deployment_id']='../outputs'
    elif location=='nested_symlink':
        target=config.parent/'outputs';target.mkdir()
        base=config.parent/'.private-runtime';base.mkdir()
        (base/'fixture').symlink_to(target,target_is_directory=True)
    elif location=='symlink':
        target=config.parent/'outputs';target.mkdir()
        (config.parent/'alias').symlink_to(target,target_is_directory=True)
        cfg['runtime_root']='alias/private'
    else:cfg['runtime_root']=location
    with pytest.raises(ValueError,match='Private runtime must be'):
        prepare_node_paths(cfg,0,config)


def test_fake_credential_stays_private_and_outside_collected_results(tmp_path,monkeypatch):
    import shlex,stat,subprocess
    from deployment.services.node import prepare_node_paths
    from scripts.cloud import connections
    if os.name!='posix' or os.getuid()==0:pytest.skip('Ordinary POSIX user required')
    config,cfg=settings(tmp_path);paths=prepare_node_paths(cfg,0,config)
    credential=paths['secrets']/'deepseek';source=tmp_path/'fake-source';source.write_text('fake-credential-for-path-test')
    run=subprocess.run
    monkeypatch.setattr(connections,'ssh_base',lambda *a:[])
    monkeypatch.setattr(connections.subprocess,'run',lambda command,**kw:run(shlex.split(command[0]),**kw))
    connections.deliver_secret({'credential_source':str(source)}, {},str(credential),owner=(os.getuid(),os.getgid()))
    assert stat.S_IMODE(credential.stat().st_mode)==0o600
    assert stat.S_IMODE(paths['secrets'].stat().st_mode)==0o700
    assert credential.read_bytes()==b'fake-credential-for-path-test'
    for collected in [config.parent/'outputs',config.parent/'logs',Path(cfg['persistent_root'])]:
        assert not credential.resolve().is_relative_to(collected.resolve())
        for file in collected.rglob('*'):
            if file.is_file():assert b'fake-credential-for-path-test' not in file.read_bytes()
