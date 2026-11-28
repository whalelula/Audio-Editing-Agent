"""ACE shares the persistent lifecycle; configured subsets limit agent tools."""
from harness_helpers import UnboundToolEndpoint
from speech_agent.execution import TurnContext
import uuid
import pytest
from speech_agent.configuration.loader import load_settings
from test_model_services import host, wait


def payload(h,operation='text2music',instruction='Piano'):
    return {'request_id':uuid.uuid4().hex,'settings':h.settings,'arguments':{
        'op':'generate','operation':operation,'instruction':instruction,
        'source_path':None,'output_dir':'/output','seed':0,'target_duration':10}}


def test_ace_modes_share_one_loaded_service(tmp_path):
    h=host(tmp_path,engine='ace_step')
    try:
        pids=[]
        for op in ('text2music','cover','extract'):
            request=payload(h,op);h.submit(request)
            pids.append(wait(h,request['request_id'])['result']['pid'])
        assert len(set(pids))==1
        assert h.status()['load_count']==1
        invalid=payload(h);invalid['arguments']['op']='separate'
        with pytest.raises(ValueError,match='operation'):h.submit(invalid)
    finally:h.close()


@pytest.mark.parametrize('failure',['cancel','slow','crash'])
def test_ace_cancel_timeout_and_crash_recover_without_retry(tmp_path,failure):
    h=host(tmp_path,timeout=.3,engine='ace_step')
    try:
        req=payload(h,instruction='slow' if failure=='cancel' else failure);h.submit(req)
        if failure=='cancel':
            wait(h,req['request_id'],'running');h.cancel(req['request_id'])
        assert wait(h,req['request_id'])['status']==('cancelled' if failure=='cancel' else 'failed')
        req=payload(h);h.submit(req)
        assert wait(h,req['request_id'])['status']=='completed'
        assert h.status()['load_count']==2
    finally:h.close()


def test_unstarted_ace_has_no_temporary_model_fallback(tmp_path):
    from speech_agent.models import EngineManager, EngineError
    manager=EngineManager({'ace_step':{},'model_services':{'state_dir':str(tmp_path)}})
    with pytest.raises(EngineError,match='not configured/running'):
        manager.ace_step(None,'Piano',str(tmp_path/'output'),operation='text2music',target_duration=10)


def test_agent_start_checks_only_configured_services(monkeypatch):
    from speech_agent.installation.runtime import check_model_services
    from speech_agent.models import remote
    called=[]
    def check(config,engine,**kwargs):
        called.append(engine)
        assert engine=='ace_step'
        return {'loaded':True}
    monkeypatch.setattr(remote,'check_service',check)
    config = load_settings(required_engines=())
    config['model_services'] = {'enabled': ['ace_step']}
    check_model_services(config)
    assert called==['ace_step']


def test_default_model_start_uses_enabled_subset(monkeypatch):
    from speech_agent.models import lifecycle as commands
    called=[]
    def start(config,engine):
        called.append(engine)
        return {'phase':'ready'}
    monkeypatch.setattr(commands,'start_service',start)
    commands.models_command({'model_services':{'enabled':['ace_step']}},'start')
    assert called==['ace_step']


def test_disabled_tools_are_neither_advertised_nor_invocable(tmp_path):
    from fastapi.testclient import TestClient
    from speech_agent.audio import Project
    from speech_agent.execution.tools import ToolExecutor
    from speech_agent.interfaces.http import create_app
    from test_tts import Perception
    project = Project.create(tmp_path/'p',None)
    service=ToolExecutor(project,
        {'model_services':{'enabled':['ace_step']}},engines=object(),perception=Perception(), context=TurnContext.create(project.root, 'Music'))
    client=TestClient(create_app(UnboundToolEndpoint(service),'test'))
    response=client.get('/tools',headers={'Authorization':'Bearer test'})
    names={tool['name'] for tool in response.json()}
    assert {'ACEStep-generate-tool','ACEStep-edit-tool','ACEStep-separate-tool','run_python'}<=names
    assert not {'AuK-edit-tool','AuK-generate-tool','StableAudio-edit-tool','sam-separation-tool'}&names
    with pytest.raises(ValueError,match='disabled'):
        service.call('AuK-generate-tool',{'instruction':'Hello'})
    assert service.context.state['tool_calls']==0
