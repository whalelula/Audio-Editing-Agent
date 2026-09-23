import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import pytest

from speech_agent.config import load_config, load_credentials
from speech_agent.cli import main


def test_credentials_are_loaded_without_copying_to_config(tmp_path,monkeypatch):
    secret=tmp_path/'key';secret.write_text('test-secret-value\n')
    monkeypatch.delenv('TEST_API_KEY',raising=False)
    config={'deepseek':{'api_key_file':str(secret),'api_key_env':'TEST_API_KEY'}}
    assert load_credentials(config)['deepseek'] is True
    assert os.environ['TEST_API_KEY']=='test-secret-value'
    assert 'test-secret-value' not in json.dumps(config)


def test_environment_takes_precedence_over_key_file(tmp_path,monkeypatch):
    monkeypatch.setenv('TEST_API_KEY','existing')
    config={'deepseek':{'api_key_file':str(tmp_path/'missing'),'api_key_env':'TEST_API_KEY'}}
    assert load_credentials(config)['deepseek'] is True
    assert os.environ['TEST_API_KEY']=='existing'


def test_config_merge_retains_model_paths(tmp_path):
    path=tmp_path/'config.json';path.write_text(json.dumps({'qwen':{'remote':{'model':'replacement'}},'auk':{'checkpoint':'weights/auk_base.safetensors'}}))
    config=load_config(path)
    assert config['qwen']['remote']['model']=='replacement'
    assert config['auk']['checkpoint'].endswith('auk_base.safetensors')


def test_run_rejects_missing_credentials_before_creating_project(tmp_path,monkeypatch,capsys):
    for key in ('DEEPSEEK_API_KEY','DASHSCOPE_API_KEY'):monkeypatch.delenv(key,raising=False)
    cfg=tmp_path/'config.json';cfg.write_text(json.dumps({'deepseek':{'api_key_file':None},'qwen':{'provider':'cloud','cloud':{'api_key_file':None}}}))
    src=tmp_path/'a.wav';sf.write(src,np.zeros(2400),24000)
    output=tmp_path/'out'
    assert main(['--config',str(cfg),'run','--audio',str(src),'--instruction','louder','--output-dir',str(output)])==2
    assert not output.exists()
    assert 'DEEPSEEK_API_KEY' in capsys.readouterr().err


def test_render_existing_project_no_api(tmp_path,capsys):
    from speech_agent.project import Project
    src=tmp_path/'a.wav';sf.write(src,np.ones(2400)*.1,24000,subtype='FLOAT')
    project=Project.create(tmp_path/'project',src,'gain')
    project.update_clip(project.clips()[0].clip_id,gain=2)
    assert main(['render','--project',str(project.root)])==0
    result=json.loads(capsys.readouterr().out)
    assert Path(result['path']).exists()
    data,_=sf.read(result['path'])
    assert abs(data.max()-.2)<1e-7


@pytest.mark.parametrize('outcome', ['success','uncertain','analysis_error'])
def test_initial_profile_precedes_first_dsh_request_and_failure_never_launches(tmp_path,monkeypatch,capsys,outcome):
    import contextlib
    import subprocess
    import sys
    from types import SimpleNamespace
    from speech_agent import cli, perception_process
    from speech_agent.perception import PerceptionError
    sys.path.insert(0,str(Path(cli.__file__).resolve().parents[1]/'scripts'))
    import launch_dsh
    order=[]; services=[]
    profile={'status':'ok','description':'One audible speaker.', 'windows':[], 'model':'test'}
    class Perception:
        def __init__(self, config):pass
        def describe(self,path,instruction=''):
            order.append('describe')
            assert instruction=='Extract the speech'
            if outcome=='analysis_error':raise PerceptionError('Invalid audio profile: malformed JSON')
            return profile
        def judge(self,*args,**kwargs):return {'status':'pass','evidence':['speech retained']}
        def close(self):order.append('close')
    @contextlib.contextmanager
    def backend(service):
        assert order==['describe']
        services.append(service)
        yield 'http://localhost:1','test-token'
    def run_dsh(task,*args):
        assert order==['describe']
        assert 'Extract the speech' in task and 'One audible speaker.' in task
        assert json.dumps(profile,ensure_ascii=False) in task
        order.append('dsh')
        s=services[0]
        if outcome=='uncertain':s.call('workflow_stop',{'reason':'Requested target is unclear.'})
        else:
            r=s.call('mixing_render',{})
            s.call('review_result',{'render_id':r['render_id']})
            s.call('workflow_finish',{'render_id':r['render_id']})
        return subprocess.CompletedProcess([],0,'','')
    monkeypatch.setattr(cli,'load_credentials',lambda cfg:{'deepseek':True,'qwen':True})
    monkeypatch.setattr(cli,'verify_runtime',lambda cfg:None)
    monkeypatch.setattr(cli,'environment_record',lambda cfg:{})
    monkeypatch.setattr(cli,'backend',backend)
    monkeypatch.setattr(perception_process,'BoundedQwenPerception',Perception)
    monkeypatch.setattr(launch_dsh,'run_dsh',run_dsh)
    src=tmp_path/'a.wav';sf.write(src,np.ones(800)*.1,8000,subtype='FLOAT')
    root=tmp_path/'out'
    args=SimpleNamespace(audio=src,output_dir=root,instruction='Extract the speech')
    cfg={'deepseek':{'api_key_env':'UNUSED_DS'},'qwen':{'provider':'cloud','cloud':{'api_key_env':'UNUSED_QWEN'}}}
    assert cli.run_task(args,cfg)==(0 if outcome=='success' else 2)
    report=json.loads((root/'report.json').read_text())
    assert order==(['describe','close'] if outcome=='analysis_error' else ['describe','dsh','close'])
    if outcome=='success':assert report['status']=='pass' and Path(report['output_path']).is_file()
    else:
        assert report['status']==('agent_error' if outcome=='analysis_error' else 'uncertain')
        assert report['output_path'] is None and not (root/'output.wav').exists()
        if outcome=='analysis_error':assert report['stage']=='initial_perception'


def test_cli_hides_custom_credentials_in_top_level_error(monkeypatch,capsys):
    from speech_agent import cli
    monkeypatch.setenv('CUSTOM_DEEPSEEK_TOKEN','private-custom-secret')
    monkeypatch.setattr(cli,'load_config',lambda path: {'deepseek':{'api_key_env':'CUSTOM_DEEPSEEK_TOKEN'}})
    def fail(config):raise RuntimeError('upstream private-custom-secret')
    monkeypatch.setattr(cli,'doctor',fail)
    assert cli.main(['doctor'])==2
    stderr=capsys.readouterr().err
    assert 'private-custom-secret' not in stderr
    assert '[REDACTED]' in stderr


@pytest.mark.parametrize('reference',[False,True])
def test_cli_accepts_text_only_and_voice_reference_without_audio(tmp_path,monkeypatch,reference):
    from speech_agent import cli
    captured=[]
    monkeypatch.setattr(cli,'load_config',lambda path:{})
    monkeypatch.setattr(cli,'run_task',lambda args,cfg:captured.append(args) or 0)
    args=['run','--instruction','Say hello','--output-dir',str(tmp_path/'out')]
    if reference: args+=['--reference-audio',str(tmp_path/'ref.wav')]
    assert cli.main(args)==0
    assert captured[0].audio is None
    assert bool(captured[0].reference_audio)==reference
