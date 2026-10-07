from speech_agent.installation import preflight
from speech_agent.models.sam import checks as sam_checks


def test_missing_weights_are_actionable_not_key_errors(tmp_path):
    checks=preflight.asset_checks({'auk':{},'sam':{}})
    assert any(x['name']=='auk.checkpoint' and not x['ok'] for x in checks)
    assert any(x['name']=='sam.judge_checkpoint' and not x['ok'] for x in checks)
    assert all('None'!=x['detail'] for x in checks)


def test_sharded_weights_require_every_shard(tmp_path):
    import json
    (tmp_path/'config.json').write_text('{}')
    (tmp_path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'missing.safetensors'}}))
    checks=preflight.asset_checks({'auk':{'qwen_path':str(tmp_path)},'sam':{}})
    assert any(not x['ok'] and 'missing.safetensors' in x['detail'] for x in checks)


def test_t5_can_infer_tokenizer_type_from_model_config(tmp_path):
    for name in ('config.json','spiece.model','model.safetensors'):(tmp_path/name).write_text('{}')
    checks=preflight.asset_checks({'auk':{},'sam':{'t5_path':str(tmp_path)}})
    assert all(x['ok'] for x in checks if x['name'].startswith('sam.t5_path'))


def test_qwen_encoder_requires_audio_processor_config(tmp_path):
    for name in ('config.json','model.safetensors','tokenizer.json','tokenizer_config.json'):(tmp_path/name).write_text('{}')
    checks=preflight.asset_checks({'auk':{'qwen_path':str(tmp_path)},'sam':{}})
    assert any(not x['ok'] and 'preprocessor_config.json' in x['detail'] for x in checks)


def test_empty_weight_index_is_not_a_model(tmp_path):
    for name in ('config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json'):(tmp_path/name).write_text('{}')
    checks=preflight.asset_checks({'auk':{'qwen_path':str(tmp_path)},'sam':{}})
    assert any(not x['ok'] and x['name']=='auk.qwen_path.index' for x in checks)


def test_sam_default_requires_span_and_clap_weights():
    checks=preflight.asset_checks({'sam':{}})
    for field in ('span_checkpoint','clap_checkpoint'):
        assert any(x['name']==f'sam.{field}' and not x['ok'] for x in checks)


def test_disabling_spans_does_not_disable_clap_requirement():
    checks=preflight.asset_checks({'sam':{'predict_spans':False}})
    assert not any(x['name'].startswith('sam.span_checkpoint') for x in checks)
    assert any(x['name']=='sam.clap_checkpoint' and not x['ok'] for x in checks)


def test_span_requires_processor_tokenizer_and_complete_weights(tmp_path):
    import json
    for name in ('config.json','tokenizer.json','tokenizer_config.json'):
        (tmp_path/name).write_text('{}')
    (tmp_path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'missing.safetensors'}}))
    checks=preflight.asset_checks({'sam':{'span_checkpoint':str(tmp_path)}})
    assert any(not x['ok'] and 'missing.safetensors' in x['detail'] for x in checks)
    assert any(not x['ok'] and 'preprocessor_config.json' in x['detail'] for x in checks)


def test_clap_checkpoint_must_be_a_file(tmp_path):
    checks=preflight.asset_checks({'sam':{'clap_checkpoint':str(tmp_path)}})
    assert any(x['name']=='sam.clap_checkpoint' and not x['ok'] for x in checks)


def test_clap_offline_cache_failure_is_actionable(tmp_path,monkeypatch):
    import subprocess
    import sys
    def unavailable(*args,**kwargs):
        return subprocess.CompletedProcess(args[0],1,'','Roberta cache incomplete')
    monkeypatch.setattr(sam_checks.subprocess,'run',unavailable)
    result=sam_checks.clap_cache_check({'python':sys.executable,'hf_cache':str(tmp_path)})
    assert not result['ok']
    assert 'roberta-base' in result['detail']
    assert 'sam.hf_cache' in result['detail']
    assert 'Roberta cache incomplete' in result['detail']


def test_clap_cache_check_preserves_transformers_cache_like_worker(tmp_path,monkeypatch):
    import subprocess
    import sys
    inherited=str(tmp_path/'inherited-cache')
    configured=str(tmp_path/'configured-hub')
    monkeypatch.setenv('TRANSFORMERS_CACHE',inherited)
    def check_cache(*args,**kwargs):
        env=kwargs['env']
        valid=env.get('TRANSFORMERS_CACHE')==inherited and env.get('HF_HUB_CACHE')==configured
        return subprocess.CompletedProcess(args[0],0 if valid else 1,'','preflight cache differs from worker')
    monkeypatch.setattr(sam_checks.subprocess,'run',check_cache)
    assert sam_checks.clap_cache_check({'python':sys.executable,'hf_cache':configured})['ok']
