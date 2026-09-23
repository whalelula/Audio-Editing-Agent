import json
import pytest
import speech_agent.config as config


def fixture_root(tmp_path, monkeypatch):
    root=tmp_path/'project'; (root/'config').mkdir(parents=True)
    (root/'config/default.json').write_text(json.dumps({'dsh':{},'deepseek':{'model':'deepseek-chat'},'qwen':{},'auk':{},'sam':{}}))
    monkeypatch.setattr(config,'V1',root)
    return root


def test_local_auto_load_and_file_relative_paths(tmp_path,monkeypatch):
    root=fixture_root(tmp_path,monkeypatch)
    (root/'config/local.json').write_text(json.dumps({'auk':{'checkpoint':'../weights/my model.safetensors','device':'cuda:3'}}))
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir()
    explicit=elsewhere/'override.json';explicit.write_text(json.dumps({'auk':{'python':'./env/bin/python'}}))
    monkeypatch.chdir(elsewhere)
    cfg=config.load_settings(explicit)
    assert cfg['auk']['device']=='cuda:3'
    assert cfg['auk']['checkpoint']==str(root/'weights/my model.safetensors')
    assert cfg['auk']['python']==str(elsewhere/'env/bin/python')


def test_service_env_used_unless_explicit_config(tmp_path,monkeypatch):
    root=fixture_root(tmp_path,monkeypatch)
    monkeypatch.setenv('DEEPSEEK_BASE_URL','https://example.test/api')
    monkeypatch.setenv('DASHSCOPE_BASE_URL','https://example.test/qwen')
    monkeypatch.setenv('MODEL_ROOT',str(tmp_path/'models'))
    (root/'config/local.json').write_text(json.dumps({'auk':{'checkpoint':'${MODEL_ROOT}/auk.safetensors'}}))
    cfg=config.load_settings()
    assert cfg['deepseek']['base_url']=='https://example.test/api'
    assert cfg['qwen']['cloud']['base_url']=='https://example.test/qwen'
    assert cfg['auk']['checkpoint']==str(tmp_path/'models/auk.safetensors')
    explicit=tmp_path/'custom.json';explicit.write_text(json.dumps({'qwen':{'cloud':{'base_url':'https://override.test'}}}))
    assert config.load_settings(explicit)['qwen']['cloud']['base_url']=='https://override.test'


def test_unset_path_variable_is_configuration_error(tmp_path,monkeypatch):
    root=fixture_root(tmp_path,monkeypatch)
    monkeypatch.delenv('UNSET_WEIGHT_ROOT',raising=False)
    (root/'config/local.json').write_text(json.dumps({'auk':{'checkpoint':'${UNSET_WEIGHT_ROOT}/a'}}))
    with pytest.raises(ValueError,match='UNSET_WEIGHT_ROOT'):
        config.load_settings()


def test_sam_extra_weights_resolve_relative_and_environment_paths(tmp_path, monkeypatch):
    root=fixture_root(tmp_path,monkeypatch)
    monkeypatch.setenv('MODEL_ROOT',str(tmp_path/'models'))
    (root/'config/local.json').write_text(json.dumps({'sam':{
        'span_checkpoint':'../weights/span',
        'clap_checkpoint':'${MODEL_ROOT}/clap/630k-best.pt',
        'hf_cache':'../cache/hub'}}))
    cfg=config.load_settings()['sam']
    assert cfg['span_checkpoint']==str(root/'weights/span')
    assert cfg['clap_checkpoint']==str(tmp_path/'models/clap/630k-best.pt')
    assert cfg['hf_cache']==str(root/'cache/hub')


@pytest.mark.parametrize('field,value',[
    ('predict_spans','true'),('predict_spans',1),('predict_spans',None),
    ('reranking_candidates',True),('reranking_candidates',0),
    ('reranking_candidates',-1),('reranking_candidates',1.5),
    ('reranking_candidates','8'),('reranking_candidates',None),
])
def test_sam_rejects_invalid_inference_options(tmp_path,monkeypatch,field,value):
    root=fixture_root(tmp_path,monkeypatch)
    (root/'config/local.json').write_text(json.dumps({'sam':{field:value}}))
    with pytest.raises(ValueError,match=f'sam.{field}'):
        config.load_settings()


@pytest.mark.parametrize('spans,count',[(True,8),(False,1)])
def test_sam_accepts_explicit_inference_options(tmp_path,monkeypatch,spans,count):
    root=fixture_root(tmp_path,monkeypatch)
    (root/'config/local.json').write_text(json.dumps({'sam':{
        'predict_spans':spans,'reranking_candidates':count}}))
    cfg=config.load_settings()['sam']
    assert cfg['predict_spans'] is spans
    assert cfg['reranking_candidates']==count
