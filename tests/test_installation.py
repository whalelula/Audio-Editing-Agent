import json
from pathlib import Path
import subprocess
import sys
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))


def test_pinned_source_and_dirty_rejection(tmp_path):
    import install_runtime as install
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
    import install_runtime as install
    with pytest.raises(subprocess.CalledProcessError):
        install.checkout({'repository':str(tmp_path/'missing'),'commit':'a'*40},tmp_path/'runtime','model')
    assert not list((tmp_path/'runtime/sources').glob('model-*'))


def test_source_lock_has_only_fixed_public_revisions():
    path=SCRIPTS.parent/'config/sources.lock.json'
    assert path.is_file()
    config=json.loads(path.read_text())
    for row in config['sources'].values():
        assert row['repository'].startswith('https://github.com/')
        assert len(row['commit'])==40 and all(c in '0123456789abcdef' for c in row['commit'])


def test_existing_managed_environment_mismatch_is_not_modified(tmp_path,monkeypatch):
    import install_runtime as install
    prefix=tmp_path/'env';(prefix/'conda-meta').mkdir(parents=True)
    monkeypatch.setattr(install,'output',lambda *args,**kwargs:'3.11.16')
    def bad(*args):raise RuntimeError('package mismatch')
    monkeypatch.setattr(install,'check_packages',bad)
    calls=[];monkeypatch.setattr(install,'run',lambda args,**kw:calls.append(args))
    with pytest.raises(RuntimeError,match='preserved'):
        install.ensure_environment('conda',prefix,'3.11.16',tmp_path/'main.lock')
    assert calls==[]


def test_conda_creation_can_resume_after_interruption(tmp_path,monkeypatch):
    import install_runtime as install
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
    import install_runtime as install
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


def test_native_addon_replaces_partial_file_only_after_validation(tmp_path):
    import bootstrap_dsh as bootstrap
    import io,tarfile
    node=tmp_path/'node';node.write_text('#!'+sys.executable+'\nimport pathlib,sys\nraise SystemExit(0 if pathlib.Path(sys.argv[-1]).read_bytes()==b"valid" else 1)\n');node.chmod(0o755)
    addon=tmp_path/'system.node';addon.write_bytes(b'partial')
    archive=tmp_path/'addon.tar'
    with tarfile.open(archive,'w') as tar:
        info=tarfile.TarInfo('package/bin/glibc/system.node');info.size=5;tar.addfile(info,io.BytesIO(b'valid'))
    bootstrap.ensure_addon(node,addon,archive,{})
    assert addon.read_bytes()==b'valid'


def test_short_download_is_not_published(tmp_path,monkeypatch):
    import install_runtime as install
    import io
    response=io.BytesIO(b'partial');response.headers={'Content-Length':'100'}
    monkeypatch.setattr(install.urllib.request,'urlopen',lambda *args,**kwargs:response)
    target=tmp_path/'archive.tgz'
    with pytest.raises(RuntimeError,match='Incomplete'):
        install.download('https://example.test/archive',target)
    assert not target.exists()


def test_existing_broken_pnpm_is_replaced_only_after_validation(tmp_path, monkeypatch):
    import bootstrap_dsh as bootstrap
    lock=bootstrap.sources_lock()
    source=tmp_path/'source';source.mkdir()
    (source/'package.json').write_text(json.dumps({'packageManager':'pnpm@'+lock['pnpm']}))
    native=source/'native/system/packages/linux-x64';native.mkdir(parents=True)
    (native/'package.json').write_text(json.dumps({'version':'1.0.0'}))
    root=tmp_path/'tools'/f'pnpm-{lock["pnpm"]}'
    old=root/'package/bin/pnpm.cjs';old.parent.mkdir(parents=True);old.write_text('broken')
    monkeypatch.setattr(bootstrap,'platform_check',lambda:None)
    monkeypatch.setattr(bootstrap,'checkout',lambda *args:source)
    monkeypatch.setattr(bootstrap,'output',lambda args:'v'+lock['node']['version'] if args[-1]=='--version' else 'test-commit')
    monkeypatch.setattr(bootstrap,'download',lambda *args:tmp_path/'archive')
    def extract(archive,destination):
        candidate=Path(destination)/'package/bin/pnpm.cjs';candidate.parent.mkdir(parents=True);candidate.write_text('valid')
    monkeypatch.setattr(bootstrap,'extract',extract)
    monkeypatch.setattr(bootstrap,'run',lambda *args,**kwargs:None)
    monkeypatch.setattr(bootstrap,'ensure_addon',lambda *args:None)
    def pnpm_command(args,**kwargs):
        valid=Path(args[1]).read_text()=='valid'
        return subprocess.CompletedProcess(args,0 if valid else 1,lock['pnpm'] if valid else '')
    monkeypatch.setattr(bootstrap.subprocess,'run',pnpm_command)
    facts=bootstrap.bootstrap(tmp_path,tmp_path/'node')
    assert Path(facts['pnpm_path']).read_text()=='valid'
    assert next((tmp_path/'tools').glob('pnpm-*.backup-*')).joinpath('package/bin/pnpm.cjs').read_text()=='broken'
