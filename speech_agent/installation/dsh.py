#!/usr/bin/env python3
"""Install the locked official compiled npm release into an isolated runtime."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import shlex
import tempfile
from .checks import output, platform_check, run, sources_lock
from .records import write_record


# Every project-facing package is installed at the official release version.
RUNTIME_PACKAGES = (
    'dsh', 'dsh-llm-deepseek-api-key', 'dsh-api-session-controller',
    'dsh-client-file-upload', 'dsh-client-connection', 'dsh-credentials-local',
    'dsh-commands', 'dsh-fs-local', 'dsh-workspace', 'dsh-storage',
    'dsh-storage-json', 'dsh-storage-domain', 'dsh-typert-registry',
    'dsh-attachment-local', 'dsh-session-query-sqlite', 'dsh-token-meter',
    'dsh-compaction-basic',
)


def verify_published_runtime(facts, *, execute=True):
    """Validate the published package and executable without touching upstream files."""
    root=Path(facts['source_dir'])
    package=root/'node_modules'/facts['package_name']
    try: metadata=json.loads((package/'package.json').read_text())
    except (OSError, ValueError) as exc: raise RuntimeError('Missing published dsh package') from exc
    if metadata.get('name')!=facts['package_name'] or metadata.get('version')!=facts['version']:
        raise RuntimeError('Published dsh package version differs from installation record')
    cli=package/'lib/bin.js'
    if Path(facts['cli_path']).resolve()!=cli.resolve() or not cli.is_file():
        raise RuntimeError('Missing or invalid compiled dsh CLI')
    if execute:
        env=dict(os.environ,PATH=str(Path(facts['node_path']).parent)+os.pathsep+os.environ.get('PATH',''))
        # Import alone is lazy; acquiring a real lock forces the native addon to load.
        with tempfile.NamedTemporaryFile(prefix='dsh-native-lock-') as native_lock:
            code="import {open} from 'node:fs/promises'; import {tryLockExclusive} from '@deepseek-ai/node-addon-system/flock'; const file=await open(process.argv[1],'r+'); try { await tryLockExclusive(file.fd); } finally { await file.close(); }"
            run([facts['node_path'],'--input-type=module','-e',code,native_lock.name],cwd=root,env=env,stdout=subprocess.DEVNULL)
        run([facts['node_path'],cli,'--help'],cwd=root,env=env,stdout=subprocess.DEVNULL)
    return facts


def verify_build_dependencies(root, expected, node):
    """Report controlled project-local repair instructions; never change a reused install."""
    missing=[]
    for name,version in expected.items():
        path=Path(root)/'node_modules'/name/'package.json'
        try: metadata=json.loads(path.read_text())
        except (OSError, ValueError): metadata={}
        if metadata.get('name')!=name or metadata.get('version')!=version:
            missing.append(f'{name}@{version}')
    if missing:
        node=Path(node)
        npm=node.parent.parent/'lib/node_modules/npm/bin/npm-cli.js'
        command=shlex.join([str(node),str(npm),'install','--prefix',str(root),
                           '--save-exact','--ignore-scripts','--no-audit','--no-fund',
                           '--registry=https://registry.npmjs.org',*missing])
        raise RuntimeError('Build dependencies missing or differ from lock: '+', '.join(missing)
                           +'; controlled project-local update: '+command)


def bootstrap(runtime, node):
    platform_check()
    runtime=Path(runtime).resolve();runtime.mkdir(parents=True,exist_ok=True)
    lock=sources_lock();node=Path(node).resolve()
    version=output([node,'--version'])
    if version!='v'+lock['node']['version']:raise RuntimeError(f'Expected Node {lock["node"]["version"]}, got {version}')
    spec=lock['sources']['dsh']
    root=runtime/'packages'/f'dsh-{spec["version"]}'
    facts={'source_dir':str(root),'cli_path':str(root/'node_modules'/spec['package']/'lib/bin.js'),
           'node_path':str(node),'package_name':spec['package'],'version':spec['version'],
           'upstream':spec['repository'],'revision':spec['commit']}
    if root.exists():
        verify_published_runtime(facts)
        verify_build_dependencies(root,lock['dsh_build'],node)
        run([node,Path(__file__).resolve().parents[2]/'dsh_plugins/build.mjs',root/'project-python'],env=dict(os.environ,PATH=str(node.parent)+os.pathsep+os.environ.get('PATH','')))
        return facts
    npm=node.parent.parent/'lib/node_modules/npm/bin/npm-cli.js'
    if not npm.is_file():raise RuntimeError(f'Missing npm in the selected Node environment: {npm}')
    env=dict(os.environ,PATH=str(node.parent)+os.pathsep+os.environ.get('PATH',''))
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.npm-dsh-',dir=root.parent) as temporary:
        candidate=Path(temporary)/'ready';candidate.mkdir()
        dependencies={f'@deepseek-ai/{name}':spec['version'] for name in RUNTIME_PACKAGES}
        dependencies.update(lock['dsh_build'])
        write_record(candidate/'package.json',{'name':'speech-agent-dsh-runtime','private':True,'type':'module','dependencies':dependencies})
        run([node,npm,'install','--prefix',candidate,'--registry=https://registry.npmjs.org',
             '--ignore-scripts','--no-audit','--no-fund'],env=env)
        candidate_facts={**facts,'source_dir':str(candidate),
                         'cli_path':str(candidate/'node_modules'/spec['package']/'lib/bin.js')}
        verify_published_runtime(candidate_facts)
        verify_build_dependencies(candidate,lock['dsh_build'],node)
        run([node,Path(__file__).resolve().parents[2]/'dsh_plugins/build.mjs',candidate/'project-python'],env=env)
        write_record(candidate/'.speech-agent-ready.json',{'version':spec['version'],'revision':spec['commit'],'node':version})
        candidate.rename(root)
    return verify_published_runtime(facts)
