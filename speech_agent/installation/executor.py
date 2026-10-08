"""Pinned installations. Staging directories are never published as usable runtimes."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request
import uuid

from .records import write_record
from .checks import output, run, sources_lock, platform_check, check_checkout, check_conda, check_packages, check_ace_snapshot, check_pip_consistency

V1=Path(__file__).resolve().parents[2]
INDEX='https://pypi.tuna.tsinghua.edu.cn/simple'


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
    pinned=V1/'dependencies/environments/tools.conda.lock'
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


def prepare_ace_checkpoints(target, repo, base, common):
    """Publish a private code/config view; shared checkpoint files stay untouched."""
    target,repo,base,common=map(Path,(target,repo,base,common))
    identity={'source':str(repo.resolve()),'base':str(base.resolve()),'common':str(common.resolve())}
    marker=target/'.speech-agent-checkpoints.json'
    if target.exists():
        if marker.is_file() and json.loads(marker.read_text())==identity:
            return target
        raise RuntimeError(f'Existing checkpoint directory preserved: {target}; choose a new private directory')
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ace-checkpoints-',dir=target.parent) as temporary:
        stage=Path(temporary)/'checkpoints';stage.mkdir()
        dit=stage/'acestep-v15-base';dit.mkdir()
        for item in base.iterdir():
            if not item.is_file() or item.name.startswith('.') or item.suffix=='.py':continue
            if item.suffix=='.json':shutil.copy2(item,dit/item.name)
            else:(dit/item.name).symlink_to(item.resolve())
        for item in (repo/'acestep/models/base').glob('*.py'):
            if item.name!='__init__.py':shutil.copy2(item,dit/item.name)
        for name in ('vae','Qwen3-Embedding-0.6B','acestep-5Hz-lm-1.7B'):
            if not (common/name).is_dir():raise RuntimeError(f'Missing ACE component: {common/name}')
            (stage/name).symlink_to((common/name).resolve(),target_is_directory=True)
        write_record(stage/marker.name,identity)
        stage.rename(target)
    return target

def ensure_environment(conda,prefix,python_version,requirements,*,external=False,conda_lock=None):
    prefix=Path(prefix)
    python=prefix/'bin/python'
    pending=conda_journal(prefix)
    name='main' if Path(requirements).name=='requirements.lock' else Path(requirements).stem
    conda_lock=Path(conda_lock) if conda_lock else V1/f'dependencies/environments/{name}.conda.lock'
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
                extra=['--extra-index-url','https://download.pytorch.org/whl/cu128'] if name=='ace_step' else []
                if selected:run([python,'-m','pip','install','--index-url',INDEX,*extra,'--no-deps','--no-build-isolation','-r',req])
        check_packages(python,requirements)
    if not external and Path(requirements).stem=='sam':
        run([python,V1/'scripts/fix_decord_metadata.py'])
    check_pip_consistency(python, allow_moss_cudnn=name=='moss_music')
    check_conda(prefix,conda_lock)
    if not external and pending.exists():pending.unlink()
    return str(python)


def moss_installation_record(config, installed, lock):
    """Record local serving inputs and the exact audited official override."""
    checkpoint = config.get('checkpoint') or str(Path(installed['repo']).parents[1]/'moss_music/checkpoints')
    return {**installed, 'checkpoint':str(Path(checkpoint).expanduser().resolve()),
        'weights':lock['weights']['moss_music'],
        'source_commit':lock['sources']['moss_music']['commit'],
        'source_paths':['python'], 'reference_source':lock['sources']['moss_music_reference'],
        'dependency_exceptions':check_pip_consistency(installed['python'],allow_moss_cudnn=True)}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--env-root',type=Path)
    parser.add_argument('--runtime',type=Path)
    from speech_agent.models.registry import model_names
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument('--base-only', action='store_true', help='Install the base runtime without models')
    selection.add_argument('--models', nargs='+', choices=model_names(), help='Install the base runtime and these models')
    parser.add_argument('--ace-base-dir',type=Path,help='Downloaded pinned ACE base repository')
    parser.add_argument('--ace-common-dir',type=Path,help='Downloaded pinned ACE common component repository')
    args=parser.parse_args(argv)
    if bool(args.ace_base_dir)!=bool(args.ace_common_dir):
        parser.error('--ace-base-dir and --ace-common-dir must be supplied together')
    platform_check()
    conda=os.environ.get('CONDA_EXE') or shutil.which('conda')
    if not conda:raise RuntimeError('Install Conda or set CONDA_EXE')
    from speech_agent.configuration.loader import load_settings
    from speech_agent.installation import select_runtime, select_env_root, installation_models
    cfg=load_settings(args.config, required_engines=())
    selected=installation_models(cfg, base_only=args.base_only, names=args.models)
    names=tuple(spec.name for spec in selected)
    if args.ace_base_dir and 'ace_step' not in names:
        parser.error('ACE checkpoint directories require ace_step among the selected models')
    from speech_agent.configuration.loader import resolve_required_paths
    resolve_required_paths(cfg, names)
    runtime=select_runtime(args.runtime,cfg,V1)
    env_root=select_env_root(args.env_root,runtime,V1,Path(output([conda,'info','--base'])))
    runtime.mkdir(parents=True,exist_ok=True)
    with (runtime/'install.lock').open('w') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock=sources_lock(V1)
        from speech_agent.installation import read_installation
        previous=read_installation(runtime,V1) if (runtime/'installation.json').is_file() else {}
        engines=dict(previous.get('engines',{}))
        python=ensure_environment(conda,env_root/'speech-editing-agent',lock['python']['main'],V1/'dependencies/requirements.lock')
        specs={spec.name: spec.installation for spec in selected}
        sources={name:checkout(lock['sources'][specs[name].source],runtime,name) for name in names}
        for name in names:
            explicit=cfg.get(name,{}).get('python')
            prefix=Path(explicit).parent.parent if explicit else env_root/f'speech-editing-agent-{name}'
            engine_python=ensure_environment(conda,prefix,lock['python'][specs[name].python],V1/specs[name].packages,external=bool(explicit),conda_lock=V1/specs[name].conda)
            engines[name]={**engines.get(name,{}),'python':engine_python,'repo':str(sources[name]),'mode':'reused' if explicit else 'managed'}
            if name == 'moss_music':
                engines[name] = moss_installation_record(cfg.get(name, {}), engines[name], lock)
        if args.ace_base_dir:
            weights=lock['weights']['ace_step']
            check_ace_snapshot(args.ace_base_dir,weights['base'],('config.json','model.safetensors','silence_latent.pt'))
            common_files=['vae/config.json','vae/diffusion_pytorch_model.safetensors']
            for component in ('Qwen3-Embedding-0.6B','acestep-5Hz-lm-1.7B'):
                common_files.extend(component+'/'+name for name in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json'))
            check_ace_snapshot(args.ace_common_dir,weights['common'],common_files)
            checkpoint_root=prepare_ace_checkpoints(runtime/'ace_step/checkpoints',sources['ace_step'],args.ace_base_dir,args.ace_common_dir)
            engines['ace_step']['checkpoint_root']=str(checkpoint_root)
            engines['ace_step']['weights']=weights
        tools=install_tools(conda,env_root,runtime,lock)
        from .dsh import bootstrap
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
