"""ACE adapter tests replace only GPU inference and the paid PE HTTP call."""
from pathlib import Path
from types import SimpleNamespace
import sys
import json
import numpy as np
import soundfile as sf
import pytest


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    from speech_agent.models.ace_step.runtime import AceRuntime
    from speech_agent.models.ace_step.pe import AcePromptEnhancer
    engine = AceRuntime.__new__(AceRuntime)
    engine.config = {'model': 'acestep-v15-base', 'lm_model': 'acestep-5Hz-lm-1.7B',
                     'steps': 50, 'flow_steps': 60, 'shift': 3, 'cfg': 7,
                     'pe_config': str(Path(__file__).parents[1] / 'resources/prompts/ace_step_pe.json'), 'deepseek': {}}
    engine.pe_rules = json.loads(Path(engine.config['pe_config']).read_text())
    engine.dit = SimpleNamespace(generate_instruction=lambda task_type, track_name=None, complete_track_classes=None:
                                f'{task_type}:{track_name}:{complete_track_classes}')
    engine.dit.build_dit_inputs = lambda **kw: ('HEADER:' + kw['caption'], 'LYRICS:' + kw['lyrics'])
    engine.dit.text_tokenizer = lambda text, **kw: {'input_ids': list(range(len(text)))}
    engine.lm = SimpleNamespace(llm_initialized=True)
    received = []
    def generate_music(dit_handler, llm_handler, params, config, save_dir=None):
        received.append((params, config))
        return SimpleNamespace(success=True, error=None, audios=[{
            'tensor': np.stack([np.full(101, .125), np.full(101, -.25)]),
            'sample_rate': 48000, 'path': '', 'params': {}}], extra_outputs={})
    monkeypatch.setitem(sys.modules, 'acestep.inference', SimpleNamespace(
        GenerationParams=SimpleNamespace, GenerationConfig=SimpleNamespace, generate_music=generate_music))
    def prepare(self, request):
        return {'caption': 'Quiet piano', 'lyrics': request.get('lyrics', ''), 'instrumental': True,
                'bpm': 120, 'keyscale': 'C major', 'timesignature': '4', 'vocal_language': 'unknown',
                'source_caption': request.get('source_description', ''), 'metadata': {'usage': {'total_tokens': 30}}}
    monkeypatch.setattr(AcePromptEnhancer, 'enhance', prepare)
    source = tmp_path / 'source.wav'
    sf.write(source, np.full((32000, 1), .125), 16000, subtype='FLOAT')
    return engine, received, source


@pytest.mark.parametrize('operation,options,task', [
    ('text2music', {'target_duration': 600}, 'text2music'),
    ('cover', {'strength': .3}, 'cover'), ('cover-nofsq', {}, 'cover-nofsq'),
    ('repaint', {'start': -1, 'end': 0}, 'repaint'),
    ('lego', {'track_name': 'guitar', 'start': 2, 'end': 5}, 'lego'),
    ('extract', {'track_name': 'vocals'}, 'extract'),
    ('complete', {'track_classes': ['bass', 'drums']}, 'complete'),
    ('flow_edit', {'source_description': 'Dry piano'}, 'cover'),
    ('flow_edit', {'source_description': 'Dry piano', 'flow_conditioning': 'cover-nofsq'}, 'cover-nofsq'),
    ('flow_edit', {'source_description': 'Dry piano', 'flow_conditioning': 'text2music'}, 'text2music'),
])
def test_official_conditioning_and_full_float_audio_are_preserved(runtime, tmp_path, operation, options, task):
    engine, received, source = runtime
    before = source.read_bytes()
    result = engine.generate({'source_path': None if operation == 'text2music' else str(source),
        'instruction': 'quiet piano', 'operation': operation, 'output_dir': str(tmp_path / 'out'), 'seed': 7,
        'reference_audio_path': str(source), **options})
    params, config = received[0]
    assert params.task_type == task
    assert params.src_audio == (None if operation == 'text2music' else str(source))
    assert params.reference_audio == str(source)
    assert params.seed == 7 and config.seeds == [7] and config.use_random_seed is False
    assert config.batch_size == 1
    assert params.inference_steps == (60 if operation == 'flow_edit' else 50)
    assert params.shift == 3 and params.guidance_scale == 7
    assert params.enable_normalization is False
    assert params.fade_in_duration == 0 and params.fade_out_duration == 0
    assert params.use_cot_caption is False and params.use_cot_lyrics is False
    assert params.use_cot_metas is (operation == 'text2music') and params.use_cot_language is False
    assert params.thinking is (operation == 'text2music')
    if operation == 'flow_edit':
        assert params.flow_edit_morph is True and params.flow_edit_source_caption == 'Dry piano'
    if operation in ('repaint', 'lego'):
        assert params.repainting_start == options['start'] and params.repainting_end == options['end']
    if 'strength' in options: assert params.audio_cover_strength == .3
    if operation == 'extract': assert 'vocals' in params.instruction
    if operation == 'complete': assert "['bass', 'drums']" in params.instruction
    audio, sr = sf.read(result['audio_path'], always_2d=True)
    assert sr == 48000 and audio.shape == (101, 2)
    assert np.all(audio[:, 0] == .125) and np.all(audio[:, 1] == -.25)
    assert source.read_bytes() == before
    assert result['metadata']['actual_duration'] == 101 / 48000
    assert result['metadata']['operation'] == operation
    assert not {'modalities', 'target_modalities', 'classification_basis'} & result['metadata'].keys()


def test_invalid_contract_fails_before_pe_and_inference(runtime, tmp_path, monkeypatch):
    from speech_agent.models.ace_step.pe import AcePromptEnhancer
    def forbidden(*a, **k): pytest.fail('invalid request reached paid PE')
    monkeypatch.setattr(AcePromptEnhancer, 'enhance', forbidden)
    engine, calls, source = runtime
    with pytest.raises(ValueError):
        engine.generate({'source_path': str(source), 'instruction': 'edit', 'operation': 'flow_edit',
                         'output_dir': str(tmp_path)})
    assert not calls


def test_pe_failure_never_reaches_inference(runtime, tmp_path, monkeypatch):
    from speech_agent.models.ace_step.pe import AcePromptEnhancer
    def rejected(*a, **k): raise ValueError('rejected PE')
    monkeypatch.setattr(AcePromptEnhancer, 'enhance', rejected)
    engine, calls, _ = runtime
    with pytest.raises(ValueError, match='rejected PE'):
        engine.generate({'instruction': 'song', 'operation': 'text2music', 'target_duration': 10,
                         'output_dir': str(tmp_path)})
    assert not calls


def test_repeated_requests_make_distinct_files_without_reload(runtime, tmp_path):
    engine, _, _ = runtime
    request = {'instruction': 'piano', 'operation': 'text2music', 'target_duration': 10, 'output_dir': str(tmp_path)}
    first, second = engine.generate(request), engine.generate(request)
    assert first['audio_path'] != second['audio_path']
    assert Path(first['audio_path']).exists() and Path(second['audio_path']).exists()


def checkpoint_fixture(tmp_path):
    for name in ('acestep-v15-base', 'vae', 'Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B'):
        folder = tmp_path / name; folder.mkdir()
        (folder / 'config.json').write_text('{}')
        (folder / 'model.safetensors').write_bytes(b'weights')
        if name == 'acestep-v15-base':
            (folder / 'silence_latent.pt').write_bytes(b'latent')
        if name.startswith(('Qwen', 'acestep-5')):
            (folder / 'tokenizer.json').write_text('{}')
            (folder / 'tokenizer_config.json').write_text('{}')
    return {'checkpoint_root': str(tmp_path), 'model': 'acestep-v15-base', 'lm_model': 'acestep-5Hz-lm-1.7B'}


def test_checkpoints_require_all_indexed_shards_without_turbo(tmp_path):
    from speech_agent.models.ace_step.runtime import validate_checkpoints
    config = checkpoint_fixture(tmp_path)
    validate_checkpoints(config)
    folder = tmp_path / 'acestep-v15-base'
    (folder / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'weight': 'missing.safetensors'}}))
    with pytest.raises(ValueError, match='missing.safetensors'): validate_checkpoints(config)


def test_startup_initializes_dit_and_lm_once_after_duration_policy(tmp_path, monkeypatch):
    from speech_agent.models.ace_step.runtime import AceRuntime
    from test_ace_paths import snapshots
    repo, base, common = snapshots(tmp_path)
    config = {'base_dir': str(base), 'common_dir': str(common), 'repo': str(repo),
              'checkpoint_root': str(tmp_path/'runtime/ace_step/checkpoints'),
              'model': 'acestep-v15-base', 'lm_model': 'acestep-5Hz-lm-1.7B'}
    config.update(device='cuda:7', pe_config=str(Path(__file__).parents[1] / 'resources/prompts/ace_step_pe.json'))
    gpu = SimpleNamespace(max_duration_with_lm=240, max_duration_without_lm=480, max_batch_size_with_lm=2)
    calls = []
    class Handler:
        def initialize_service(self, **kwargs):
            assert self._ensure_models_present(checkpoint_path=Path(config['checkpoint_root']), config_path=config['model'], prefer_source=None) is None
            calls.append(('dit', kwargs)); return 'ready', True
    class LM:
        def initialize(self, **kwargs):
            assert gpu.max_duration_with_lm == 600 and gpu.max_duration_without_lm == 600
            assert gpu.max_batch_size_with_lm == 2
            calls.append(('lm', kwargs)); self.llm_initialized=True; return 'ready', True
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(bfloat16='bf16', cuda=SimpleNamespace(
        set_device=lambda device: calls.append(('device', device)), is_available=lambda: True)))
    monkeypatch.setitem(sys.modules, 'acestep.handler', SimpleNamespace(AceStepHandler=Handler))
    monkeypatch.setitem(sys.modules, 'acestep.llm_inference', SimpleNamespace(LLMHandler=LM))
    monkeypatch.setitem(sys.modules, 'acestep.gpu_config', SimpleNamespace(get_global_gpu_config=lambda: gpu))
    engine = AceRuntime(config)
    assert [call[0] for call in calls] == ['device', 'dit', 'lm']
    assert calls[1][1]['device'] == 'cuda' and calls[1][1]['offload_to_cpu'] is False
    assert calls[2][1]['backend'] == 'pt' and calls[2][1]['dtype'] == 'bf16'
    assert engine.lm.llm_initialized


def test_request_deepseek_config_and_source_offset(runtime, tmp_path, monkeypatch):
    from speech_agent.models.ace_step.pe import AcePromptEnhancer
    engine, calls, source = runtime
    original = AcePromptEnhancer.enhance
    def check(self, request):
        assert self.deepseek == {'model': 'request-specific-model'}
        return original(self, request)
    monkeypatch.setattr(AcePromptEnhancer, 'enhance', check)
    result = engine.generate({'source_path': str(source), 'instruction': 'piano', 'operation': 'repaint',
        'start': -1, 'end': 0, 'output_dir': str(tmp_path), 'deepseek': {'model': 'request-specific-model'}})
    assert result['metadata']['source_offset_in_output'] == 1


def test_full_lego_and_local_lego_have_distinct_output_scope(runtime, tmp_path):
    engine, _, source = runtime
    request = {'source_path': str(source), 'instruction': 'guitar', 'operation': 'lego',
               'track_name': 'guitar', 'output_dir': str(tmp_path)}
    full = engine.generate(request)
    local = engine.generate({**request, 'start': .5, 'end': 1})
    assert full['metadata']['output_scope'] == 'single_generated_stem'
    assert local['metadata']['output_scope'] == 'generated_track_with_unedited_source_regions'


def test_text_generation_keeps_metadata_completion_and_separate_flow_schedule(runtime, tmp_path):
    engine, calls, source = runtime
    engine.config.pop('shift')
    engine.generate({'instruction': 'piano', 'target_duration': 10, 'output_dir': str(tmp_path)})
    engine.generate({'instruction': 'piano', 'operation': 'flow_edit', 'source_description': 'dry piano',
                     'source_path': str(source), 'output_dir': str(tmp_path)})
    assert calls[0][0].use_cot_metas is True
    assert calls[0][0].shift == 1
    assert calls[1][0].shift == 3


def test_output_does_not_trust_user_supplied_revisions(runtime, tmp_path):
    engine, _, _ = runtime
    engine.config.update(source_commit='source-commit', model_revision='dit-revision', common_revision='shared-revision')
    result = engine.generate({'instruction': 'piano', 'target_duration': 10, 'output_dir': str(tmp_path)})
    assert result['metadata']['source_commit'] is None
    assert result['metadata']['model_revision'] is None
    assert result['metadata']['common_revision'] is None


def test_instrumental_control_reaches_official_lyric_condition(runtime, tmp_path):
    engine, calls, _ = runtime
    engine.generate({'instruction': 'instrumental piano', 'target_duration': 10, 'instrumental': True,
                     'output_dir': str(tmp_path)})
    assert calls[0][0].lyrics == '[Instrumental]'


@pytest.mark.parametrize('field,value,options', [
    ('caption', 'x' * 256, {}), ('lyrics', 'x' * 2048, {}),
    ('source_caption', 'x' * 256, {'operation': 'flow_edit', 'source_description': 'source'}),
])
def test_overlong_formatted_conditions_fail_before_inference(runtime, tmp_path, monkeypatch, field, value, options):
    from speech_agent.models.ace_step.pe import AcePromptEnhancer
    original = AcePromptEnhancer.enhance
    def prepare(self, request):
        result = original(self, request)
        result[field] = value
        return result
    monkeypatch.setattr(AcePromptEnhancer, 'enhance', prepare)
    engine, calls, source = runtime
    request = {'instruction': 'piano', 'output_dir': str(tmp_path), **options}
    if options: request['source_path'] = str(source)
    else: request['target_duration'] = 10
    with pytest.raises(ValueError, match='tokens'): engine.generate(request)
    assert not calls


def test_final_lm_metadata_is_recorded_separately_from_pe_conditions(runtime, tmp_path, monkeypatch):
    engine, _, _ = runtime
    inference = sys.modules['acestep.inference']
    original = inference.generate_music
    def generate(*args, **kwargs):
        result = original(*args, **kwargs)
        result.extra_outputs = {'lm_metadata': {'bpm': 103, 'duration': 10, 'keyscale': 'C# major', 'timesignature': '4'}}
        return result
    monkeypatch.setattr(inference, 'generate_music', generate)
    result = engine.generate({'instruction': 'piano', 'target_duration': 10, 'output_dir': str(tmp_path)})
    assert result['metadata']['lm_metadata'] == {'bpm': 103, 'duration': 10, 'keyscale': 'C# major', 'timesignature': '4'}
    assert result['metadata']['pe'] == {'usage': {'total_tokens': 30}}
    assert 'audio_codes' not in result['metadata']
