#!/usr/bin/env python3
"""Install the locked official dsh checkout; never copy a machine-local repository."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time
from install_runtime import checkout,download,extract,output,platform_check,run,sources_lock,write_record


def ensure_addon(node,addon,archive,env):
    addon=Path(addon)
    def valid(path):
        return path.is_file() and subprocess.run([str(node),'-e','require(process.argv[1])',str(path)],
                  env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
    if valid(addon):return
    addon.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.addon-',dir=addon.parent) as temporary:
        candidate=Path(temporary)/'system.node'
        with tarfile.open(archive) as bundle:
            entry=bundle.extractfile('package/bin/glibc/system.node')
            if entry is None:raise RuntimeError('Native addon missing from official package')
            with candidate.open('xb') as target:shutil.copyfileobj(entry,target)
        if not valid(candidate):raise RuntimeError('Downloaded native addon cannot load; previous file preserved')
        os.replace(candidate,addon)


def bootstrap(runtime, node):
    platform_check()
    runtime=Path(runtime).resolve();runtime.mkdir(parents=True,exist_ok=True)
    lock=sources_lock();node=Path(node).resolve()
    version=output([node,'--version'])
    if version!='v'+lock['node']['version']:raise RuntimeError(f'Expected Node {lock["node"]["version"]}, got {version}')
    source=checkout(lock['sources']['dsh'],runtime,'dsh')
    package=json.loads((source/'package.json').read_text())
    if package['packageManager']!='pnpm@'+lock['pnpm']:raise RuntimeError('pnpm version differs from pinned dsh packageManager')
    root=runtime/'tools'/f'pnpm-{lock["pnpm"]}'
    pnpm=root/'package/bin/pnpm.cjs'
    def pnpm_valid(path):
        if not path.is_file():return False
        result=subprocess.run([str(node),str(path),'--version'],capture_output=True,text=True)
        return result.returncode==0 and result.stdout.strip()==lock['pnpm']
    if not pnpm_valid(pnpm):
        archive=download(f'https://registry.npmjs.org/pnpm/-/pnpm-{lock["pnpm"]}.tgz',runtime/'downloads'/f'pnpm-{lock["pnpm"]}.tgz')
        root.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.pnpm-',dir=root.parent) as temporary:
            candidate=Path(temporary)/'ready';candidate.mkdir()
            extract(archive,candidate)
            if not pnpm_valid(candidate/'package/bin/pnpm.cjs'):raise RuntimeError('pnpm archive did not validate')
            if root.exists():root.rename(root.with_name(root.name+f'.backup-{time.time_ns()}'))
            candidate.rename(root)
    env=dict(os.environ,PATH=str(node.parent)+os.pathsep+os.environ.get('PATH',''))
    stamp=source/'.speech-agent-ready.json'
    ready=stamp.is_file() and (source/'node_modules/tsx/dist/esm/index.mjs').is_file()
    if not ready:
        run([node,pnpm,'install','--frozen-lockfile','--ignore-scripts'],cwd=source,env=env)
    native=source/'native/system/packages/linux-x64'
    native_version=json.loads((native/'package.json').read_text())['version']
    addon=native/'bin/glibc/system.node'
    archive=download('https://registry.npmjs.org/@deepseek-ai/node-addon-system-linux-x64/-/'
                         f'node-addon-system-linux-x64-{native_version}.tgz',runtime/'downloads'/f'node-addon-{native_version}.tgz')
    ensure_addon(node,addon,archive,env)
    # Test the actual native addon, TS loader and CLI before publishing a new path.
    run([node,'-e','require(process.argv[1])',addon],env=env)
    run([node,'--import',source/'node_modules/tsx/dist/esm/index.mjs',source/'apps/cli/src/bin.ts','--help'],
        cwd=source,env={**env,'TSX_TSCONFIG_PATH':str(source/'tsconfig.json')},stdout=subprocess.DEVNULL)
    facts={'source_dir':str(source),'node_path':str(node),'pnpm_path':str(pnpm),
           'upstream':lock['sources']['dsh']['repository'],'revision':output(['git','-C',source,'rev-parse','HEAD'])}
    write_record(stamp,{'commit':facts['revision'],'node':version,'pnpm':lock['pnpm']})
    return facts
