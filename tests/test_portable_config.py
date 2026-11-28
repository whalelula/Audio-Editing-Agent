import json
import pytest
import speech_agent.configuration.loader as config


def fixture_root(tmp_path, monkeypatch):
    root=tmp_path/'project'; (root/'config').mkdir(parents=True)
    loop = json.loads((config.V1/'config/default.json').read_text())['loop']
    (root/'config/default.json').write_text(json.dumps({'dsh':{}, 'deepseek':{'model':'deepseek-chat'},
                                                       'qwen':{}, 'auk':{}, 'sam':{}, 'loop':loop}))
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
    monkeypatch.setenv('MODEL_ROOT',str(tmp_path/'models'))
    (root/'config/local.json').write_text(json.dumps({'auk':{'checkpoint':'${MODEL_ROOT}/auk.safetensors'}}))
    cfg=config.load_settings()
    assert cfg['deepseek']['base_url']=='https://example.test/api'
    assert cfg['auk']['checkpoint']==str(tmp_path/'models/auk.safetensors')
    explicit=tmp_path/'custom.json';explicit.write_text(json.dumps({'qwen':{'remote':{'base_url':'https://override.test'}}}))
    assert config.load_settings(explicit)['qwen']['remote']['base_url']=='https://override.test'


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


def test_overridden_unresolved_path_does_not_block_loading(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    monkeypatch.delenv('UNSET_OLD_WEIGHTS', raising=False)
    (root/'config/local.json').write_text(json.dumps({'auk': {
        'checkpoint': '${UNSET_OLD_WEIGHTS}/old', 'config': '../weights/config.yaml',
    }}))
    directory = tmp_path/'override'
    directory.mkdir()
    explicit = directory/'settings.json'
    explicit.write_text(json.dumps({'auk': {'checkpoint': './new.safetensors'}}))
    cfg = config.load_settings(explicit)
    assert cfg['auk']['checkpoint'] == str(directory/'new.safetensors')
    assert cfg['auk']['config'] == str(root/'weights/config.yaml')


def test_unused_model_path_does_not_block_audio_configuration(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    monkeypatch.delenv('UNSET_INACTIVE_WEIGHTS', raising=False)
    (root/'config/local.json').write_text(json.dumps({
        'auk': {'checkpoint': '${UNSET_INACTIVE_WEIGHTS}/auk'},
        'model_services': {'enabled': []},
    }))
    assert config.load_settings()['model_services']['enabled'] == []


@pytest.mark.parametrize('patch', [{'plugnis': {}}, {'auk': {'checkpont': 'weights'}},
                                  {'dsh': {'timeot_seconds': 10}}])
def test_unknown_configuration_fields_are_errors(tmp_path, monkeypatch, patch):
    root = fixture_root(tmp_path, monkeypatch)
    (root/'config/local.json').write_text(json.dumps(patch))
    with pytest.raises(ValueError, match='Unknown configuration'):
        config.load_settings()


def test_explicit_model_use_validates_deferred_path_and_keeps_its_origin(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    monkeypatch.delenv('LATER_MODEL_ROOT', raising=False)
    (root/'config/local.json').write_text(json.dumps({
        'auk': {'checkpoint': '${LATER_MODEL_ROOT}/auk'}, 'model_services': {'enabled': []},
    }))
    cfg = config.load_settings()
    with pytest.raises(ValueError, match='LATER_MODEL_ROOT'):
        config.resolve_required_paths(cfg, ['auk'])
    monkeypatch.setenv('LATER_MODEL_ROOT', '../new-weights')
    config.resolve_required_paths(cfg, ['auk'])
    assert cfg['auk']['checkpoint'] == str(root/'new-weights/auk')


def test_deferred_credential_path_keeps_config_directory_when_environment_becomes_available(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    monkeypatch.delenv('LATER_KEY_FOLDER', raising=False)
    for variable in ('TEST_DEFERRED_KEY', 'DEEPSEEK_API_KEY'):
        monkeypatch.setenv(variable, '')
    (root/'config/local.json').write_text(json.dumps({'deepseek': {
        'api_key_file': '${LATER_KEY_FOLDER}/key', 'api_key_env': 'TEST_DEFERRED_KEY',
    }}))
    cfg = config.load_settings()
    directory = root/'config/keys'
    directory.mkdir()
    (directory/'key').write_text('fixture-secret')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('LATER_KEY_FOLDER', 'keys')
    assert config.load_credentials({'deepseek': cfg['deepseek']})['deepseek'] is True


def test_dsh_model_layers_are_independent_of_pe(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    monkeypatch.setenv('DEEPSEEK_MODEL', 'pe-model')
    monkeypatch.setenv('DEEPSEEK_BASE_URL', 'https://pe.test/v1')
    monkeypatch.setenv('DSH_MODEL', 'main-env')
    monkeypatch.setenv('DSH_BASE_URL', 'https://main.test/anthropic')
    monkeypatch.setenv('DSH_MAX_TOKENS', '4096')
    cfg = config.load_settings()
    assert cfg['deepseek']['model'] == 'pe-model'
    assert cfg['dsh']['model'] == 'main-env'
    assert cfg['dsh']['base_url'] == 'https://main.test/anthropic'
    assert cfg['dsh']['max_tokens'] == 4096
    (root/'config/local.json').write_text(json.dumps({'dsh': {'model':'main-local'}}))
    explicit = tmp_path/'explicit.json'
    explicit.write_text(json.dumps({'dsh': {'model': 'main-explicit'}}))
    assert config.load_settings()['dsh']['model'] == 'main-local'
    assert config.load_settings(explicit)['dsh']['model'] == 'main-explicit'
    assert config.load_settings(explicit)['deepseek']['model'] == 'pe-model'


def test_dsh_credential_file_does_not_replace_pe_key(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    (root/'config/key').write_text('main-secret')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'pe-secret')
    monkeypatch.delenv('MAIN_AGENT_KEY', raising=False)
    (root/'config/local.json').write_text(json.dumps({'dsh': {
        'api_key_env': 'MAIN_AGENT_KEY', 'api_key_file': 'key'}}))
    cfg = config.load_settings()
    assert config.load_credentials(cfg)['dsh'] is True
    assert config.os.environ['MAIN_AGENT_KEY'] == 'main-secret'
    assert config.os.environ['DEEPSEEK_API_KEY'] == 'pe-secret'
    assert 'main-secret' not in json.dumps(config.safe_config(cfg))


@pytest.mark.parametrize('field,value', [('max_tokens', 0), ('max_tokens', -1),
    ('max_tokens', True), ('max_tokens', '8192')])
def test_dsh_rejects_invalid_output_limit(tmp_path, monkeypatch, field, value):
    root = fixture_root(tmp_path, monkeypatch)
    (root/'config/local.json').write_text(json.dumps({'dsh': {field: value}}))
    with pytest.raises(ValueError, match='dsh.max_tokens'):
        config.load_settings()


@pytest.mark.parametrize('effort', ['off', 'low', 'high', 'max'])
def test_dsh_reasoning_effort_respects_configuration_layers(tmp_path, monkeypatch, effort):
    root = fixture_root(tmp_path, monkeypatch)
    defaults = root/'config/default.json'
    settings = json.loads(defaults.read_text())
    settings['dsh']['reasoning_effort'] = 'high'
    defaults.write_text(json.dumps(settings))
    assert config.load_settings()['dsh']['reasoning_effort'] == 'high'
    (root/'config/local.json').write_text(json.dumps({'dsh': {'reasoning_effort': effort}}))
    assert config.load_settings()['dsh']['reasoning_effort'] == effort
    explicit = tmp_path/'explicit.json'
    explicit.write_text(json.dumps({'dsh': {'reasoning_effort': 'low'}}))
    assert config.load_settings(explicit)['dsh']['reasoning_effort'] == 'low'


@pytest.mark.parametrize('effort', ['medium', 'HIGH', ' high ', '', None, True, 1, [], {}])
def test_dsh_rejects_invalid_reasoning_effort(tmp_path, monkeypatch, effort):
    root = fixture_root(tmp_path, monkeypatch)
    (root/'config/local.json').write_text(json.dumps({'dsh': {'reasoning_effort': effort}}))
    with pytest.raises(ValueError, match=r'dsh.reasoning_effort must'):
        config.load_settings()


def test_dsh_can_share_pe_file_credential_without_sharing_model_settings(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    (root/'config/pe-key').write_text('shared-secret')
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    (root/'config/local.json').write_text(json.dumps({'deepseek': {'api_key_file':'pe-key'}}))
    cfg = config.load_settings()
    credentials = config.load_credentials(cfg)
    assert credentials['deepseek'] is True
    assert credentials['dsh'] is True


def test_custom_main_agent_credential_is_redacted_from_errors():
    from speech_agent.models.errors import redact_secrets
    cfg={'dsh':{'api_key_env':'MAIN_ONLY_KEY'}}
    assert redact_secrets('Provider failed: main-sensitive-token',cfg,
                          {'MAIN_ONLY_KEY':'main-sensitive-token'})=='Provider failed: [REDACTED]'


@pytest.mark.parametrize('main_source', ['environment', 'file'])
def test_custom_pe_credential_does_not_replace_independent_main_default(tmp_path, monkeypatch, main_source):
    monkeypatch.setenv('PE_ONLY_KEY', 'independent-pe-token')
    cfg={'deepseek': {'api_key_env':'PE_ONLY_KEY'},
         'dsh': {'api_key_env':'DEEPSEEK_API_KEY'}}
    if main_source=='environment':
        monkeypatch.setenv('DEEPSEEK_API_KEY', 'independent-main-token')
    else:
        monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
        key=tmp_path/'main-key';key.write_text('independent-main-token')
        cfg['dsh']['api_key_file']=str(key)
    credentials=config.load_credentials(cfg)
    assert credentials=={'deepseek':True,'dsh':True}
    assert config.os.environ['PE_ONLY_KEY']=='independent-pe-token'
    assert config.os.environ['DEEPSEEK_API_KEY']=='independent-main-token'


def test_listener_sampling_settings_from_project_override_reach_qwen(tmp_path, monkeypatch):
    import base64
    import io
    import httpx
    import soundfile as sf
    from speech_agent.perception.config import resolve_qwen
    from speech_agent.perception.transport import RemoteTransport

    fixture_root(tmp_path, monkeypatch)
    override = tmp_path / 'listening.json'
    override.write_text(json.dumps({
        'qwen': {'remote': {'max_tokens': 320, 'temperature': 0.35}},
        'loop': {'experts': {'moss': {'generation': {'max_new_tokens': 700, 'top_k': 3}}}},
    }))
    cfg = config.load_settings(override)
    assert cfg['loop']['experts']['moss']['generation'] == {
        'max_new_tokens': 700, 'top_k': 3, 'top_p': 1.0, 'temperature': 1.0}

    source = tmp_path / 'source.flac'
    sf.write(source, [0.25, -0.5], 8000)

    def check_request(request):
        body = json.loads(request.content)
        assert (body['max_tokens'], body['temperature']) == (320, 0.35)
        part = body['messages'][1]['content'][-1]
        header, payload = part['audio_url']['url'].split(',', 1)
        wav = io.BytesIO(base64.b64decode(payload, validate=True))
        assert header == 'data:audio/wav;base64' and sf.info(wav).format == 'WAV'
        wav.seek(0)
        samples, rate = sf.read(wav)
        assert rate == 8000 and list(samples) == [0.25, -0.5]
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': '{}'}}]})

    transport = RemoteTransport(resolve_qwen(cfg['qwen']), transport=httpx.MockTransport(check_request))
    assert transport.audio_json_once('Review the audio and report.', {'phase': 'pre'},
                                     {'source': source}, {'type': 'object'}) == {}


@pytest.mark.parametrize('key,value', [
    ('max_new_tokens', 0), ('max_new_tokens', True), ('top_p', 1.1), ('temperature', 0), ('top_k', -1),
])
def test_invalid_moss_sampling_is_rejected_at_project_load(tmp_path, monkeypatch, key, value):
    fixture_root(tmp_path, monkeypatch)
    override = tmp_path / 'listening.json'
    override.write_text(json.dumps({'loop': {'experts': {'moss': {'generation': {key: value}}}}}))
    with pytest.raises(ValueError, match=key):
        config.load_settings(override)
