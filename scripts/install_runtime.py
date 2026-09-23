"""Pinned installations. Staging directories are never published as usable runtimes."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import urllib.parse
import uuid

V1=Path(__file__).resolve().parents[1]
INDEX='https://pypi.tuna.tsinghua.edu.cn/simple'


def run(args,**kwargs):
    return subprocess.run([str(x) for x in args],check=True,**kwargs)


def output(args,**kwargs):
    return subprocess.check_output([str(x) for x in args],text=True,**kwargs).strip()


def write_record(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(record,indent=2)+'\n')
    os.replace(temporary,path)


def sources_lock():
    return json.loads((V1/'config/sources.lock.json').read_text())


def platform_check():
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','amd64'):
        raise RuntimeError('V1 installation supports Linux x86_64 only')
    libc,version=platform.libc_ver()
    if libc!='glibc' or tuple(map(int,version.split('.')[:2]))<(2,28):
        raise RuntimeError('glibc >= 2.28 is required')


def check_checkout(destination,spec):
    head=output(['git','-C',destination,'rev-parse','HEAD'])
    if head!=spec['commit']:
        raise RuntimeError(f'Wrong source commit in {destination}: {head}')
    if output(['git','-C',destination,'status','--porcelain','--untracked-files=no']):
        raise RuntimeError(f'Source has modified tracked files: {destination}; preserve it and use a fresh runtime directory')


def checkout(spec,runtime,name):
    parent=Path(runtime)/'sources';parent.mkdir(parents=True,exist_ok=True)
    destination=parent/f'{name}-{spec["commit"]}'
    if destination.exists():
        check_checkout(destination,spec)
        return destination
    with tempfile.TemporaryDirectory(prefix='.fetch-',dir=parent) as temporary:
        stage=Path(temporary)/'source'
        run(['git','init','--quiet',stage])
        run(['git','-C',stage,'remote','add','origin',spec['repository']])
        run(['git','-C',stage,'fetch','--quiet','--depth','1','origin',spec['commit']])
        run(['git','-C',stage,'checkout','--quiet','--detach','FETCH_HEAD'])
        check_checkout(stage,spec)
        stage.rename(destination)
    return destination


def download(url,path):
    path=Path(path)
    if path.is_file():return path
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.part')
    try:
        with urllib.request.urlopen(url,timeout=120) as source,temporary.open('wb') as target:
            shutil.copyfileobj(source,target)
            expected=source.headers.get('Content-Length')
            if expected is not None and target.tell()!=int(expected):
                raise RuntimeError(f'Incomplete download: {url}; rerun installation')
        os.replace(temporary,path)
    finally:
        if temporary.exists():temporary.unlink()
    return path


def extract(archive,destination):
    with tarfile.open(archive) as bundle:
        # data_filter rejects paths, devices and links escaping the destination.
        bundle.extractall(destination,filter='data')


def conda_journal(prefix):
    prefix=Path(prefix)
    return prefix.parent/f'.{prefix.name}.speech-installing.json'


def check_conda(prefix,lock):
    records=[json.loads(p.read_text()) for p in (Path(prefix)/'conda-meta').glob('*.json')]
    installed={r.get('fn') or f'{r["name"]}-{r["version"]}-{r["build"]}.tar.bz2' for r in records}
    expected={Path(urllib.parse.urlsplit(row).path).name for row in Path(lock).read_text().splitlines() if row.startswith('https://')}
    missing=expected-installed
    if missing:raise RuntimeError('Conda builds differ from lock: '+', '.join(sorted(missing)))


def create_conda(conda,prefix,lock):
    """Recover only installer-owned prefixes; never recreate somebody's environment."""
    prefix=Path(prefix);pending=conda_journal(prefix)
    if prefix.exists() and not pending.exists():
        check_conda(prefix,lock)
        return
    if pending.exists():
        journal=json.loads(pending.read_text())
        if journal!={'prefix':str(prefix.resolve()),'lock':str(Path(lock).resolve())}:
            raise RuntimeError(f'Unrecognized interrupted install: {pending}')
    else:
        write_record(pending,{'prefix':str(prefix.resolve()),'lock':str(Path(lock).resolve())})
    # conda create removes existing complete envs; install must be used to resume those.
    command='install' if (prefix/'conda-meta/history').is_file() else 'create'
    run([conda,command,'--yes','--prefix',prefix,'--file',lock])



def install_tools(conda,env_root,runtime,lock):
    prefix=Path(env_root)/'speech-editing-agent-tools'
    pinned=V1/'environments/tools.conda.lock'
    create_conda(conda,prefix,pinned)
    check_conda(prefix,pinned)
    node=prefix/'bin/node'
    if output([node,'--version'])!='v'+lock['node']['version']:
        raise RuntimeError(f'Node version differs from lock in {prefix}; choose another --env-root')
    root=Path(runtime)/'tools';root.mkdir(parents=True,exist_ok=True)
    ffmpeg=root/f'ffmpeg-{lock["ffmpeg"]["version"]}-amd64-static'/'ffmpeg'
    if not ffmpeg.is_file():
        archive=download(lock['ffmpeg']['url'],Path(runtime)/'downloads'/Path(lock['ffmpeg']['url']).name)
        with tempfile.TemporaryDirectory(prefix='.ffmpeg-',dir=root) as temporary:
            extract(archive,temporary)
            source=Path(temporary)/ffmpeg.parent.name
            run([source/'ffmpeg','-v','error','-f','lavfi','-i','sine=duration=0.1','-af','rubberband=tempo=1.1:pitch=1.1','-f','null','-'])
            source.rename(ffmpeg.parent)
    if not output([ffmpeg,'-version']).startswith('ffmpeg version '+lock['ffmpeg']['version']):
        raise RuntimeError('FFmpeg version does not match source lock')
    if 'rubberband' not in output([ffmpeg,'-hide_banner','-filters']):raise RuntimeError('FFmpeg lacks Rubber Band')
    if conda_journal(prefix).exists():conda_journal(prefix).unlink()
    return {'node_path':str(node),'ffmpeg_path':str(ffmpeg)}


def check_packages(python,requirements):
    # JSON returned by the selected interpreter, not the installer's environment.
    code='import importlib.metadata as m,json,sys; print(json.dumps({d.metadata["Name"].lower().replace("_","-"):{"version":d.version,"direct":json.loads(d.read_text("direct_url.json") or "{}")} for d in m.distributions()}))'
    versions=json.loads(output([python,'-c',code]))
    missing=[]
    for line in Path(requirements).read_text().splitlines():
        line=line.strip()
        if not line or line.startswith('#'):continue
        if ' @ ' in line:
            name=line.split(' @ ',1)[0];wanted=None
        else:
            name,wanted=line.split('==',1)
        info=versions.get(name.lower().replace('_','-'),{})
        got=info.get('version')
        if got is None or wanted and got!=wanted:missing.append(f'{name}: expected {wanted or "installed"}, got {got}')
        if ' @ git+' in line and got:
            revision=line.rsplit('@',1)[1]
            if info.get('direct',{}).get('vcs_info',{}).get('commit_id')!=revision:
                missing.append(f'{name}: expected Git commit {revision}')
    if missing:raise RuntimeError('Environment differs from required packages: '+'; '.join(missing))


def ensure_environment(conda,prefix,python_version,requirements,*,external=False):
    prefix=Path(prefix)
    python=prefix/'bin/python'
    pending=conda_journal(prefix)
    name='main' if Path(requirements).name=='requirements.lock' else Path(requirements).stem
    conda_lock=V1/f'environments/{name}.conda.lock'
    if external:
        if not python.is_file():raise RuntimeError(f'Missing external Python: {python}')
    elif not prefix.exists() or pending.exists():
        create_conda(conda,prefix,conda_lock)
    if output([python,'-c','import sys; print(".".join(map(str,sys.version_info[:3])))'])!=python_version:
        raise RuntimeError(f'Python in {prefix} must be {python_version}; environment was not changed')
    try:check_packages(python,requirements)
    except RuntimeError:
        if external:raise
        if not pending.exists():
            raise RuntimeError(f'Existing environment preserved: {prefix}. Required versions differ; choose a new --env-root.')
        # Only managed environments may be completed/repaired. No dependency re-solving.
        rows=Path(requirements).read_text().splitlines()
        with tempfile.TemporaryDirectory(prefix='speech-requirements-') as temp:
            for label,vcs in [('wheels',False),('vcs',True)]:
                selected=[row for row in rows if bool(' @ git+' in row)==vcs]
                req=Path(temp)/(label+'.txt');req.write_text('\n'.join(selected)+'\n')
                if selected:run([python,'-m','pip','install','--index-url',INDEX,'--no-deps','--no-build-isolation','-r',req])
        check_packages(python,requirements)
    if not external and Path(requirements).stem=='sam':
        run([python,V1/'scripts/fix_decord_metadata.py'])
    run([python,'-m','pip','check'])
    check_conda(prefix,conda_lock)
    if not external and pending.exists():pending.unlink()
    return str(python)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--env-root',type=Path)
    parser.add_argument('--runtime',type=Path)
    args=parser.parse_args(argv)
    platform_check()
    conda=os.environ.get('CONDA_EXE') or shutil.which('conda')
    if not conda:raise RuntimeError('Install Conda or set CONDA_EXE')
    sys.path.insert(0,str(V1))
    from speech_agent.config import load_settings
    from speech_agent.installation import select_runtime, select_env_root
    cfg=load_settings(args.config)
    runtime=select_runtime(args.runtime,cfg,V1)
    env_root=select_env_root(args.env_root,runtime,V1,Path(output([conda,'info','--base'])))
    runtime.mkdir(parents=True,exist_ok=True)
    with (runtime/'install.lock').open('w') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock=sources_lock()
        python=ensure_environment(conda,env_root/'speech-editing-agent',lock['python']['main'],V1/'requirements.lock')
        sources={name:checkout(lock['sources'][name],runtime,name) for name in ('auk','sam')}
        engines={}
        for name in ('auk','sam'):
            explicit=cfg.get(name,{}).get('python')
            prefix=Path(explicit).parent.parent if explicit else env_root/f'speech-editing-agent-{name}'
            engine_python=ensure_environment(conda,prefix,lock['python'][name],V1/f'environments/{name}.lock',external=bool(explicit))
            engines[name]={'python':engine_python,'repo':str(sources[name]),'mode':'reused' if explicit else 'managed'}
        tools=install_tools(conda,env_root,runtime,lock)
        from bootstrap_dsh import bootstrap
        dsh=bootstrap(runtime=runtime,node=Path(tools['node_path']))
        facts={'installation_version':1,'dsh':dsh,'project_root':str(V1),'main_python':python,'env_root':str(env_root),'engines':engines,'tools':tools}
        write_record(runtime/'installation.json',facts)
        # Shell launcher reads this data as a path, never sources it as shell code.
        (V1/'.runtime').mkdir(exist_ok=True)
        pointer=V1/'.runtime/runtime-path'
        temporary=pointer.with_name('runtime-path.'+uuid.uuid4().hex+'.tmp')
        temporary.write_text(str(runtime)+'\n')
        os.replace(temporary,pointer)
        print('Installation complete. Configure weights, GPU devices and API keys, then run ./run doctor.')


if __name__=='__main__':
    main()
