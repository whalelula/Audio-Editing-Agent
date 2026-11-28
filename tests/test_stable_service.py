import uuid
import pytest
from speech_agent.configuration.loader import load_settings
from test_model_services import host, wait, endpoint


def payload(h, instruction='Piano', operation='text_to_audio'):
    return {'request_id': uuid.uuid4().hex, 'settings': h.settings,
            'arguments': {'op':'generate','operation':operation,'source_path':None,
                          'instruction':instruction,'target_duration':2,'output_dir':'/output',
                          'strength':None,'regions':None,'source_description':None,'seed':0}}


def test_stable_service_generation_editing_reuse_and_reject_other_operations(tmp_path):
    h=host(tmp_path,engine='stable_audio')
    try:
        results=[]
        for op in ('text_to_audio','inpaint'):
            req=payload(h,operation=op); h.submit(req)
            results.append(wait(h,req['request_id'])['result'])
        assert results[0]['pid']==results[1]['pid']
        assert h.status()['load_count']==1
        bad=payload(h);bad['arguments']['op']='edit'
        with pytest.raises(ValueError,match='operation'):h.submit(bad)
    finally:h.close()


@pytest.mark.parametrize('failure',['cancel','slow','crash'])
def test_stable_service_failure_and_recovery(tmp_path,failure):
    h=host(tmp_path,timeout=.3,engine='stable_audio')
    try:
        req=payload(h,'slow' if failure=='cancel' else failure); h.submit(req)
        if failure=='cancel':
            wait(h,req['request_id'],'running');h.cancel(req['request_id'])
        assert wait(h,req['request_id'])['status']==('cancelled' if failure=='cancel' else 'failed')
        req=payload(h);h.submit(req)
        assert wait(h,req['request_id'])['status']=='completed'
        assert h.status()['load_count']==2
    finally:h.close()


def test_stable_manager_requests_existing_service_and_never_loads_locally(tmp_path):
    from speech_agent.models import EngineManager, EngineError
    m=EngineManager({'stable_audio':{},'model_services':{'state_dir':str(tmp_path)}})
    with pytest.raises(EngineError,match='not configured/running'):
        m.stable_audio(None,'Piano',str(tmp_path/'out'),operation='text_to_audio',target_duration=2)


def test_missing_stable_service_does_not_block_other_models(monkeypatch):
    from speech_agent.installation.runtime import check_model_services
    from speech_agent.models import remote
    seen=[]
    def check(config,engine,*,require_loaded=False):
        seen.append((engine, require_loaded))
        if engine=='stable_audio':raise RuntimeError('not running')
        return {'loaded':True}
    monkeypatch.setattr(remote,'check_service',check)
    config = load_settings(required_engines=())
    config['model_services'] = {'enabled': ['sam', 'auk']}
    check_model_services(config)
    assert seen==[('sam',False),('auk',False)]
