"""Read-only installation checks using only the Python standard library."""
from __future__ import annotations
import json
import platform
import re
from pathlib import Path
import subprocess
import urllib.parse
from speech_agent.python_environment import isolated_python_environment

V1 = Path(__file__).resolve().parents[2]

def run(args,**kwargs):
    kwargs.setdefault('env', isolated_python_environment())
    return subprocess.run([str(x) for x in args],check=True,**kwargs)

def output(args,**kwargs):
    kwargs.setdefault('env', isolated_python_environment())
    return subprocess.check_output([str(x) for x in args],text=True,**kwargs).strip()

def sources_lock(root=None):
    return json.loads((Path(root or V1)/'dependencies/sources.lock.json').read_text())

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

def check_conda(prefix,lock):
    records=[json.loads(p.read_text()) for p in (Path(prefix)/'conda-meta').glob('*.json')]
    installed={r.get('fn') or f'{r["name"]}-{r["version"]}-{r["build"]}.tar.bz2' for r in records}
    expected={Path(urllib.parse.urlsplit(row).path).name for row in Path(lock).read_text().splitlines() if row.startswith('https://')}
    missing=expected-installed
    if missing:raise RuntimeError('Conda builds differ from lock: '+', '.join(sorted(missing)))

def check_packages(python,requirements):
    # JSON returned by the selected interpreter, not the installer's environment.
    code='import importlib.metadata as m,json,re; print(json.dumps({re.sub(r"[-_.]+","-",d.metadata["Name"].lower()):{"version":d.version,"direct":json.loads(d.read_text("direct_url.json") or "{}")} for d in m.distributions()}))'
    versions=json.loads(output([python,'-c',code]))
    missing=[]
    for line in Path(requirements).read_text().splitlines():
        line=line.strip()
        if not line or line.startswith('#'):continue
        if ' @ ' in line:
            name=line.split(' @ ',1)[0];wanted=None
        else:
            name,wanted=line.split('==',1)
        info=versions.get(re.sub(r'[-_.]+', '-', name.lower()),{})
        got=info.get('version')
        if got is None or wanted and got!=wanted:missing.append(f'{name}: expected {wanted or "installed"}, got {got}')
        if ' @ ' in line and ' @ git+' not in line and got:
            expected_url=line.split(' @ ',1)[1]
            if urllib.parse.unquote(info.get('direct',{}).get('url',''))!=urllib.parse.unquote(expected_url):
                missing.append(f'{name}: expected wheel URL {expected_url}')
        if ' @ git+' in line and got:
            revision=line.rsplit('@',1)[1]
            if info.get('direct',{}).get('vcs_info',{}).get('commit_id')!=revision:
                missing.append(f'{name}: expected Git commit {revision}')
    if missing:raise RuntimeError('Environment differs from required packages: '+'; '.join(missing))


MOSS_CUDNN_EXCEPTION = ('torch 2.9.1 has requirement nvidia-cudnn-cu12==9.10.2.21; '
    'platform_system == "Linux" and platform_machine == "x86_64", '
    'but you have nvidia-cudnn-cu12 9.16.0.29.')


def check_pip_consistency(python, *, allow_moss_cudnn=False):
    """Audit only the experimentally verified official cuDNN override."""
    result = subprocess.run([str(python),'-m','pip','check'],capture_output=True,text=True,env=isolated_python_environment())
    rows = result.stdout.strip().splitlines()
    if result.returncode == 0:
        return []
    if (allow_moss_cudnn and result.returncode == 1
            and rows == [MOSS_CUDNN_EXCEPTION] and not result.stderr.strip()):
        return rows
    raise RuntimeError('Dependency consistency check failed: '+result.stdout.strip()+' '+result.stderr.strip())

def check_ace_snapshot(root, spec, files):
    """Read Hugging Face download provenance without rehashing multi-GB weights."""
    root=Path(root)
    for name in files:
        path=root/name
        if not path.is_file() or path.stat().st_size==0:
            raise RuntimeError(f'Missing or empty ACE checkpoint file: {path}')
        metadata=root/'.cache/huggingface/download'/(name+'.metadata')
        recorded=metadata.read_text().splitlines() if metadata.is_file() else []
        if not recorded or recorded[0]!=spec['revision']:
            raise RuntimeError(f'ACE checkpoint revision not verified: {path}; download the pinned snapshot with huggingface_hub.snapshot_download')
