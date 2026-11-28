import json
from pathlib import Path
import subprocess
import sys
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'


def test_pinned_source_and_dirty_rejection(tmp_path):
    import speech_agent.installation.executor as install
    remote=tmp_path/'remote';remote.mkdir()
    def git(*args):return subprocess.check_output(['git','-C',str(remote),*args],text=True).strip()
    git('init');git('config','user.email','test@example.test');git('config','user.name','Test')
    (remote/'file').write_text('first');git('add','.');git('commit','-m','first');first=git('rev-parse','HEAD')
    (remote/'file').write_text('second');git('commit','-am','second')
    dest=install.checkout({'repository':str(remote),'commit':first},tmp_path/'runtime','model')
    assert (dest/'file').read_text()=='first'
    assert install.checkout({'repository':str(remote),'commit':first},tmp_path/'runtime','model')==dest
    (dest/'file').write_text('changed')
    with pytest.raises(RuntimeError,match='modified'):
        install.checkout({'repository':str(remote),'commit':first},tmp_path/'runtime','model')


def test_failed_fetch_does_not_publish_installation(tmp_path):
    import speech_agent.installation.executor as install
    with pytest.raises(subprocess.CalledProcessError):
        install.checkout({'repository':str(tmp_path/'missing'),'commit':'a'*40},tmp_path/'runtime','model')
    assert not list((tmp_path/'runtime/sources').glob('model-*'))


def test_source_lock_has_only_fixed_public_revisions():
    path=SCRIPTS.parent/'dependencies/sources.lock.json'
    assert path.is_file()
    config=json.loads(path.read_text())
    for name, row in config['sources'].items():
        if name == 'moss_transcribe':
            assert row['repository'] == 'https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize'
            assert row['commit'] == config['weights'][name]['revision']
        else:
            assert row['repository'].startswith('https://github.com/')
        assert len(row['commit'])==40 and all(c in '0123456789abcdef' for c in row['commit'])


def test_existing_managed_environment_mismatch_is_not_modified(tmp_path,monkeypatch):
    import speech_agent.installation.executor as install
    prefix=tmp_path/'env';(prefix/'conda-meta').mkdir(parents=True)
    monkeypatch.setattr(install,'output',lambda *args,**kwargs:'3.11.16')
    def bad(*args):raise RuntimeError('package mismatch')
    monkeypatch.setattr(install,'check_packages',bad)
    calls=[];monkeypatch.setattr(install,'run',lambda args,**kw:calls.append(args))
    with pytest.raises(RuntimeError,match='preserved'):
        install.ensure_environment('conda',prefix,'3.11.16',tmp_path/'main.lock')
    assert calls==[]


def test_conda_creation_can_resume_after_interruption(tmp_path,monkeypatch):
    import speech_agent.installation.executor as install
    prefix=tmp_path/'env';lock=tmp_path/'env.lock';lock.write_text('@EXPLICIT\n')
    calls=[]
    def interrupted(args,**kwargs):
        calls.append(args);prefix.mkdir(exist_ok=True)
        if len(calls)==1:raise subprocess.CalledProcessError(1,args)
        (prefix/'conda-meta').mkdir(exist_ok=True)
    monkeypatch.setattr(install,'run',interrupted)
    with pytest.raises(subprocess.CalledProcessError):install.create_conda('conda',prefix,lock)
    install.create_conda('conda',prefix,lock)
    assert len(calls)==2
    assert (prefix/'conda-meta').is_dir()


def test_conda_check_rejects_different_native_build(tmp_path):
    import speech_agent.installation.executor as install
    prefix=tmp_path/'env';(prefix/'conda-meta').mkdir(parents=True)
    (prefix/'conda-meta/ffmpeg.json').write_text(json.dumps({'fn':'ffmpeg-7.1.1-wrong.conda'}))
    lock=tmp_path/'native.lock';lock.write_text('@EXPLICIT\nhttps://example.test/linux-64/ffmpeg-7.1.1-gpl.conda\n')
    with pytest.raises(RuntimeError,match='ffmpeg'):
        install.check_conda(prefix,lock)


def test_runtime_selection_respects_config_and_rejects_conflict(tmp_path):
    from speech_agent import installation as install
    cfg={'dsh':{'runtime_dir':str(tmp_path/'configured')}}
    assert install.select_runtime(None,cfg,tmp_path)==tmp_path/'configured'
    with pytest.raises(ValueError,match='conflict'):
        install.select_runtime(tmp_path/'other',cfg,tmp_path)


def test_published_verifier_rejects_unloadable_native_addon_without_changes(tmp_path):
    import speech_agent.installation.dsh as bootstrap
    node=tmp_path/'node'
    node.write_text('#!'+sys.executable+'\nimport sys\nraise SystemExit(1 if "-e" in sys.argv else 0)\n')
    node.chmod(0o755)
    package=tmp_path/'node_modules/@deepseek-ai/dsh'
    (package/'lib').mkdir(parents=True)
    (package/'package.json').write_text(json.dumps({'name':'@deepseek-ai/dsh','version':'0.2.0-rc.2'}))
    cli=package/'lib/bin.js';cli.write_text('preserved')
    facts={'source_dir':str(tmp_path),'node_path':str(node),'cli_path':str(cli),
           'package_name':'@deepseek-ai/dsh','version':'0.2.0-rc.2'}
    with pytest.raises(subprocess.CalledProcessError):
        bootstrap.verify_published_runtime(facts)
    assert cli.read_text()=='preserved'


def test_short_download_is_not_published(tmp_path,monkeypatch):
    import speech_agent.installation.executor as install
    import io
    response=io.BytesIO(b'partial');response.headers={'Content-Length':'100'}
    monkeypatch.setattr(install.urllib.request,'urlopen',lambda *args,**kwargs:response)
    target=tmp_path/'archive.tgz'
    with pytest.raises(RuntimeError,match='Incomplete'):
        install.download('https://example.test/archive',target)
    assert not target.exists()


def test_published_runtime_verifier_rejects_wrong_package_version(tmp_path):
    import speech_agent.installation.dsh as bootstrap
    source = tmp_path/'runtime'
    package = source/'node_modules/@deepseek-ai/dsh'
    package.mkdir(parents=True)
    (package/'package.json').write_text(json.dumps({'name':'@deepseek-ai/dsh', 'version':'0.1.0'}))
    facts = {'source_dir':str(source), 'node_path':sys.executable,
             'version':'0.2.0-rc.2', 'package_name':'@deepseek-ai/dsh',
             'cli_path':str(package/'lib/bin.js')}
    with pytest.raises(RuntimeError, match='version'):
        bootstrap.verify_published_runtime(facts)


def test_published_installation_authority_rejects_wrong_cli_path(tmp_path, monkeypatch):
    from test_installation_authority import fake_install
    import speech_agent.configuration.loader as config
    install, root, _ = fake_install(tmp_path, monkeypatch)
    install.main([])
    record = root/'.runtime/installation.json'
    facts = json.loads(record.read_text())
    facts['dsh']['cli_path'] = '/outside/lib/bin.js'
    record.write_text(json.dumps(facts))
    with pytest.raises(ValueError, match='dsh'):
        config.load_config()


def test_bootstrap_preserves_invalid_existing_published_runtime(tmp_path, monkeypatch):
    import speech_agent.installation.dsh as bootstrap
    lock=bootstrap.sources_lock()
    destination=tmp_path/'packages/dsh-0.2.0-rc.2'
    destination.mkdir(parents=True)
    marker=destination/'user-file'
    marker.write_text('keep')
    monkeypatch.setattr(bootstrap,'platform_check',lambda:None)
    monkeypatch.setattr(bootstrap,'output',lambda args:'v'+lock['node']['version'])
    with pytest.raises(RuntimeError, match='Missing published'):
        bootstrap.bootstrap(tmp_path,tmp_path/'node')
    assert marker.read_text()=='keep'


def test_failed_npm_install_does_not_publish_runtime(tmp_path, monkeypatch):
    import speech_agent.installation.dsh as bootstrap
    lock=bootstrap.sources_lock()
    node=tmp_path/'env/bin/node'
    npm=tmp_path/'env/lib/node_modules/npm/bin/npm-cli.js'
    npm.parent.mkdir(parents=True);npm.write_text('unused')
    monkeypatch.setattr(bootstrap,'platform_check',lambda:None)
    monkeypatch.setattr(bootstrap,'output',lambda args:'v'+lock['node']['version'])
    def failed(args,**kwargs):
        raise subprocess.CalledProcessError(1,args)
    monkeypatch.setattr(bootstrap,'run',failed)
    with pytest.raises(subprocess.CalledProcessError):
        bootstrap.bootstrap(tmp_path/'runtime',node)
    assert not (tmp_path/'runtime/packages/dsh-0.2.0-rc.2').exists()


def test_repeated_bootstrap_reports_missing_build_dependency_without_mutation(tmp_path, monkeypatch):
    import speech_agent.installation.dsh as bootstrap
    lock=bootstrap.sources_lock()
    prefix=tmp_path/'packages/dsh-0.2.0-rc.2'
    package=prefix/'node_modules/@deepseek-ai/dsh'
    (package/'lib').mkdir(parents=True)
    (package/'package.json').write_text(json.dumps({'name':'@deepseek-ai/dsh','version':'0.2.0-rc.2'}))
    cli=package/'lib/bin.js';cli.write_text('unchanged-cli')
    for name,version in lock['dsh_build'].items():
        if name=='typescript':continue
        target=prefix/'node_modules'/name/'package.json'
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps({'name':name,'version':version}))
    monkeypatch.setattr(bootstrap,'platform_check',lambda:None)
    monkeypatch.setattr(bootstrap,'output',lambda args:'v'+lock['node']['version'])
    monkeypatch.setattr(bootstrap,'run',lambda *args,**kwargs:None)
    with pytest.raises(RuntimeError,match='typescript.*6.0.3'):
        bootstrap.bootstrap(tmp_path,tmp_path/'node')
    assert cli.read_text()=='unchanged-cli'
    assert not (prefix/'node_modules/typescript').exists()
