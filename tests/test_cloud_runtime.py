import json
from pathlib import Path
import pytest


def test_node_role_uses_global_rank_never_local_rank():
    from deployment.services.node import node_index
    assert node_index({'RANK':'1','LOCAL_RANK':'0','WORLD_SIZE':'2'},2)==1
    with pytest.raises(ValueError): node_index({'LOCAL_RANK':'0'},2)
    with pytest.raises(ValueError): node_index({'RANK':'0','WORLD_SIZE':'8'},2)


def test_layout_keeps_models_on_exclusive_cards():
    from deployment.services.node import validate_layout
    nodes=[{'services':{'qwen':[0,1],'sam':[2],'auk':[3]}},
           {'services':{'stable_audio':[0],'ace_step':[1]}}]
    validate_layout(nodes,4)
    nodes[0]['services']['sam']=[1]
    with pytest.raises(ValueError,match='GPU'): validate_layout(nodes,4)


def test_snapshot_allowlist_excludes_private_and_image_files(tmp_path):
    from deployment.package_services import package_services
    root=tmp_path/'source';root.mkdir()
    for rel in ['speech_agent/models/a.py','config/default.json','resources/prompts/p.json',
                'dependencies/sources.lock.json','deployment/services/node.py',
                'config/local.json','.keys/ds','deployment/image/build-config.json','speech_agent/__pycache__/a.pyc']:
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
    config=tmp_path/'cloud.json';config.write_text(json.dumps({'deployment_id':'fixture'}))
    result=package_services(root,tmp_path/'package',config)
    output=Path(result['snapshot_path'])
    metadata=(output/'snapshot.json').read_text()
    assert json.loads(metadata)['snapshot_path']=='.'
    assert str(tmp_path) not in metadata
    assert (output/'speech_agent/models/a.py').is_file()
    assert not (output/'config/local.json').exists()
    assert not (output/'.keys').exists()
    assert not (output/'deployment/image').exists()
    assert not (output/'speech_agent/__pycache__').exists()
    with pytest.raises(FileExistsError):package_services(root,output,config)



def test_qwen_command_uses_configured_concurrency():
    from deployment.services.node import qwen_command
    cfg=dict(model_mount_path='/models',model_blob_prefix='selected',
        qwen=dict(port=1234,model_subdirectory='qwen',served_model_name='fixture',
                  max_model_len=8192,max_num_seqs=5,gpu_memory_utilization=.9,
                  dtype='bfloat16',max_audios_per_request=1))
    command=qwen_command(cfg,{'python':'/recorded/python'})
    assert command[command.index('--max-num-seqs')+1]=='5'
    cfg['qwen']['max_num_seqs']=3
    command=qwen_command(cfg,{'python':'/recorded/python'})
    assert command[command.index('--max-num-seqs')+1]=='3'


@pytest.mark.parametrize(('confirmed','policy','lifetime','valid'),[
    (True,'manual',None,True),(True,'manual',60,True),
    (False,'manual',None,False),(True,'after_validation',None,False)])
def test_node_lifetime_requires_explicit_authorized_policy(tmp_path,monkeypatch,confirmed,policy,lifetime,valid):
    from deployment.services import node
    cfg=dict(resource_selection_confirmed=confirmed,stop_policy=policy,max_runtime_seconds=lifetime,
             gpus_per_node=4,nodes=[{'services':{'qwen':[0,1],'sam':[2],'auk':[3]}},
                                   {'services':{'stable_audio':[0],'ace_step':[1]}}])
    config=tmp_path/'cloud.json';config.write_text(json.dumps(cfg))
    monkeypatch.setattr(node.sys,'argv',['node','--config',str(config)])
    monkeypatch.setenv('RANK','0');monkeypatch.setenv('WORLD_SIZE','2')
    class BeforeServiceStartup(Exception):pass
    def prepare(*args):raise BeforeServiceStartup
    monkeypatch.setattr(node,'prepare_node_paths',prepare)
    if valid:
        with pytest.raises(BeforeServiceStartup):node.main()
    else:
        with pytest.raises(ValueError,match='authorized lifetime'):node.main()


def test_node_preserves_deployed_sam_tokenizer_cache(tmp_path,monkeypatch):
    from deployment.services import node
    source=tmp_path/'models/selected/tokenizers';source.mkdir(parents=True)
    (source/'tokenizer.json').write_text('{}')
    models=tmp_path/'models/selected'
    (models/'roberta').mkdir()
    root=tmp_path/'private';root.mkdir()
    cache=root/'cache';cache.mkdir()
    cfg=dict(resource_selection_confirmed=True,stop_policy='manual',max_runtime_seconds=None,
             gpus_per_node=4,nodes=[{'services':{'qwen':[0,1],'sam':[2],'auk':[3]}},
                                   {'services':{'stable_audio':[0],'ace_step':[1]}}],
             model_mount_path=str(tmp_path/'models'),model_blob_prefix='selected',
             environment_record=str(tmp_path/'missing-installation-record'),
             sam_tokenizer_cache=dict(model_source='tokenizers',runtime_subdirectory='tokenizers/hub',
                                      roberta_source='roberta'))
    config=tmp_path/'cloud.json';config.write_text(json.dumps(cfg))
    monkeypatch.setattr(node.sys,'argv',['node','--config',str(config)])
    monkeypatch.setenv('RANK','0');monkeypatch.setenv('WORLD_SIZE','2')
    monkeypatch.setattr(node,'prepare_node_paths',lambda *args:dict(root=root,cache=cache,logs=root/'logs',
                                                                  controls=root/'controls',secrets=root/'secrets'))
    # Stop at the image-record boundary, before any subprocess or model can start.
    with pytest.raises(FileNotFoundError,match='missing-installation-record'):node.main()
    assert (cache/'tokenizers/hub/tokenizer.json').read_text()=='{}'
    assert (cache/'tokenizers/hub/models--roberta-base').resolve()==models/'roberta'


@pytest.mark.parametrize('tool_use',[True,False])
def test_deepseek_probe_thinking_tool_call_requires_actual_tool_evidence(monkeypatch,tool_use):
    import httpx
    from scripts.cloud.verify_services import deepseek_case
    from speech_agent.configuration import loader
    # The real current upstream rejects forced tool_choice while Thinking is on.
    def upstream(request):
        body=json.loads(request.content)
        if request.url.path=='/anthropic/v1/messages':
            if body.get('tool_choice',{}).get('type')=='tool':
                return httpx.Response(400,json={'type':'error','error':{
                    'type':'invalid_request_error','message':'Thinking mode does not support this tool_choice'}})
            content=([{'type':'tool_use','id':'fixture-call','name':'record_status','input':{'status':'ready'}}]
                     if tool_use else [{'type':'text','text':'ready'}])
            return httpx.Response(200,headers={'x-relay-request-id':'tool-id'},json={
                'id':'fixture-tool','type':'message','role':'assistant','model':'fixture',
                'content':content,'stop_reason':'tool_use' if tool_use else 'end_turn',
                'stop_sequence':None,'usage':{'input_tokens':1,'output_tokens':1}})
        if body.get('stream'):
            data='data: '+json.dumps({'id':'fixture-stream','choices':[{'delta':{'content':'ready'}}]})+'\n\n'
            return httpx.Response(200,headers={'x-failover-request-id':'stream-id'},content=data+'data: [DONE]\n\n')
        return httpx.Response(200,headers={'x-relay-request-id':'backend-id','x-failover-request-id':'ordinary-id'},json={
            'id':'fixture-ordinary','choices':[{'message':{'role':'assistant','content':'ready'}}]})
    client=httpx.Client
    monkeypatch.setattr(httpx,'Client',lambda **kw:client(transport=httpx.MockTransport(upstream),**kw))
    monkeypatch.setenv('DEEPSEEK_PROBE_TEST_KEY','fixture-only')
    monkeypatch.setattr(loader,'load_credentials',lambda config:None)
    config={'dsh':{'api_key_env':'DEEPSEEK_PROBE_TEST_KEY'},
            'deepseek':{'model':'fixture','base_url':'http://127.0.0.1:12345'}}
    if not tool_use:
        with pytest.raises(ValueError,match='tool call failed'):deepseek_case(config)
    else:
        result=deepseek_case(config)
        assert result['request_ids']==['ordinary-id','stream-id','tool-id']
        assert result['tool_call']['content'][0]['input']=={'status':'ready'}
