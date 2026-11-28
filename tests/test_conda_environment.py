"""The launcher follows the selected installation, never a same-name environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest

V1=Path(__file__).resolve().parents[1]


def installed_launcher(tmp_path):
    root=tmp_path/'project';root.mkdir()
    for name in ('run',):shutil.copy2(V1/name,root/name)
    for name in ('scripts','speech_agent','config','dependencies','resources'):
        shutil.copytree(V1/name,root/name,ignore=shutil.ignore_patterns('__pycache__','local.json'))
    base=tmp_path/'conda';(base/'bin').mkdir(parents=True)
    (base/'bin/python').symlink_to(sys.executable)
    conda=base/'bin/conda'
    conda.write_text(f'''#!{sys.executable}
import json,sys,os
if sys.argv[1:] == ['info','--base']:
 print({str(base)!r})
elif sys.argv[1] == 'run':
 print(json.dumps({{'args':sys.argv[1:], 'pythonpath':os.environ.get('PYTHONPATH')}}))
else: raise SystemExit(4)
''');conda.chmod(0o755)
    runtime=tmp_path/'custom-runtime';runtime.mkdir()
    prefix=tmp_path/'custom-envs/speech-editing-agent';(prefix/'conda-meta').mkdir(parents=True)
    (prefix/'bin').mkdir();(prefix/'bin/python').symlink_to(sys.executable)
    lock=json.loads((root/'dependencies/sources.lock.json').read_text())
    facts={'installation_version':1,'project_root':str(root),'main_python':str(prefix/'bin/python'),
           'env_root':str(prefix.parent),'engines':{},'tools':{'node_path':'/managed/node','ffmpeg_path':'/managed/ffmpeg'},
           'dsh':{'source_dir':str(runtime/'packages'/f'dsh-{lock["sources"]["dsh"]["version"]}'),
                  'cli_path':str(runtime/'packages'/f'dsh-{lock["sources"]["dsh"]["version"]}'/'node_modules/@deepseek-ai/dsh/lib/bin.js'),
                  'package_name':'@deepseek-ai/dsh','version':lock['sources']['dsh']['version'],
                  'revision':lock['sources']['dsh']['commit'],'node_path':'/managed/node'}}
    for name in ('auk','sam','stable_audio','ace_step'):
        facts['engines'][name]={'repo':str(runtime/'sources'/f'{name}-{lock["sources"][name]["commit"]}'),'python':f'/managed/{name}/bin/python'}
    facts['engines']['ace_step']['checkpoint_root'] = str(runtime/'ace_step/checkpoints')
    (runtime/'installation.json').write_text(json.dumps(facts))
    (root/'.runtime').mkdir();(root/'.runtime/runtime-path').write_text(str(runtime)+'\n')
    env=dict(os.environ,CONDA_EXE=str(conda))
    for name in ('SPEECH_AGENT_ENV_ROOT','SPEECH_AGENT_NODE'):env.pop(name,None)
    return root,runtime,prefix,env


@pytest.mark.parametrize('active',[None,'auk'])
def test_run_selects_recorded_environment_and_preserves_arguments(tmp_path,active):
    root,runtime,prefix,env=installed_launcher(tmp_path)
    if active:env['CONDA_PREFIX']='/existing/'+active
    env['CONDA_ENVS_PATH']='/old/envs'
    result=subprocess.run([str(root/'run'),'run','--instruction','A space and $literal'],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    payload=json.loads(result.stdout)
    assert payload['args']==['run','--no-capture-output','--prefix',str(prefix),'python','-m','speech_agent','run','--instruction','A space and $literal']
    assert payload['pythonpath'].split(os.pathsep)[0]==str(root)


def test_missing_installation_never_guesses_same_named_environment(tmp_path):
    root,runtime,prefix,env=installed_launcher(tmp_path)
    (runtime/'installation.json').unlink()
    result=subprocess.run([str(root/'run'),'doctor'],env=env,text=True,capture_output=True)
    assert result.returncode!=0
    assert 'setup_env.sh' in result.stderr
    assert not result.stdout


def test_legacy_environment_override_rejected(tmp_path):
    root,runtime,prefix,env=installed_launcher(tmp_path)
    env['SPEECH_AGENT_ENV_ROOT']=str(prefix.parent)
    result=subprocess.run([str(root/'run'),'doctor'],env=env,text=True,capture_output=True)
    assert result.returncode!=0
    assert 'SPEECH_AGENT_ENV_ROOT' in result.stderr


def test_explicit_config_selects_matching_main_environment(tmp_path):
    root,runtime,prefix,env=installed_launcher(tmp_path)
    other=tmp_path/'other-runtime';other.mkdir()
    facts=json.loads((runtime/'installation.json').read_text())
    second=tmp_path/'other-envs/speech-editing-agent';(second/'conda-meta').mkdir(parents=True)
    (second/'bin').mkdir();(second/'bin/python').symlink_to(sys.executable)
    facts['main_python']=str(second/'bin/python');facts['env_root']=str(second.parent)
    facts['dsh']['source_dir']=facts['dsh']['source_dir'].replace(str(runtime),str(other))
    facts['dsh']['cli_path']=facts['dsh']['cli_path'].replace(str(runtime),str(other))
    for value in facts['engines'].values():value['repo']=value['repo'].replace(str(runtime),str(other))
    facts['engines']['ace_step']['checkpoint_root'] = str(other/'ace_step/checkpoints')
    (other/'installation.json').write_text(json.dumps(facts))
    override=tmp_path/'override.json';override.write_text(json.dumps({'dsh':{'runtime_dir':str(other)}}))
    result=subprocess.run([str(root/'run'),'--config',str(override),'doctor'],env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    args=json.loads(result.stdout)['args']
    assert args[args.index('--prefix')+1]==str(second)


def test_missing_conda_does_not_use_other_python(tmp_path):
    result=subprocess.run([str(V1/'run'),'doctor'],env=dict(os.environ,CONDA_EXE=str(tmp_path/'absent')),text=True,capture_output=True)
    assert result.returncode!=0
    assert 'Conda' in result.stderr
