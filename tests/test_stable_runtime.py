"""The adapter preserves the official API, waveform and complete output."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    from speech_agent.models.stable_audio.runtime import StableAudioRuntime
    runtime = StableAudioRuntime.__new__(StableAudioRuntime)
    runtime.config = {'checkpoint': 'medium.safetensors', 'steps': 8, 'model': 'medium', 'revision': 'fixed-version',
                      'pe_config': str(Path(__file__).parents[1] / 'resources/prompts/stable_audio_pe.json')}
    runtime.pe_rules = json.loads(Path(runtime.config['pe_config']).read_text())
    runtime.text_conditioner = SimpleNamespace(max_length=256,
        tokenizer=lambda prompts, **kwargs: {'input_ids': [[1, 2, 3]]})
    runtime.model_config = {'sample_size': 16777216, 'sample_rate': 44100, 'audio_channels': 2}
    received = []
    def generate(**kwargs):
        received.append(kwargs)
        return np.stack([np.full(44, .125), np.full(44, -.25)])[None]
    runtime.model = SimpleNamespace(generate=generate)
    from speech_agent.models.stable_audio import pe as stable_pe
    monkeypatch.setattr(stable_pe.StablePromptEnhancer, 'enhance', lambda self, request: {
        'prompt': 'TrackType: SFX, rain.',
        'metadata': {'instruction': request['instruction'], 'prompt': 'TrackType: SFX, rain.'}})
    source = tmp_path / 'source.wav'
    sf.write(source, np.full((32000, 1), .125), 16000, subtype='FLOAT')
    def load(path):
        wave, sr = sf.read(path, dtype='float32', always_2d=True)
        return wave.T, sr
    monkeypatch.setitem(sys.modules, 'torchaudio', SimpleNamespace(load=load))
    return runtime, received, source


@pytest.mark.parametrize('operation,options', [
    ('text_to_audio', {'target_duration': 130}),
    ('audio_to_audio', {'target_duration': 2, 'strength': .35}),
    ('inpaint', {'target_duration': 2, 'regions': [{'start': .25, 'end': .5}, {'start': 1, 'end': 1.5}]}),
    ('continuation', {'target_duration': 5}),
])
def test_runtime_translates_roles_without_waveform_changes(runtime, tmp_path, operation, options):
    engine, received, source = runtime
    result = engine.generate({'instruction': 'rain', 'operation': operation, 'seed': 7,
                              'source_path': None if operation == 'text_to_audio' else str(source),
                              'output_dir': str(tmp_path / 'out'), 'deepseek': {}, **options})
    args = received[0]
    assert args['sample_size'] == 16777216 and args['duration'] == options['target_duration']
    assert args['seed'] == 7 and args['steps'] == 8 and args['batch_size'] == 1
    assert 'chunked_decode' not in args and 'negative_prompt' not in args
    if operation != 'text_to_audio':
        sr, wave = args['init_audio' if operation == 'audio_to_audio' else 'inpaint_audio']
        assert sr == 16000 and wave.shape == (1, 32000)
        assert np.all(wave == .125)
    if operation == 'audio_to_audio': assert args['init_noise_level'] == .35
    if operation == 'inpaint':
        assert args['inpaint_mask_start_seconds'] == [.25, 1]
        assert args['inpaint_mask_end_seconds'] == [.5, 1.5]
    if operation == 'continuation':
        assert args['inpaint_mask_start_seconds'] == 2
        assert args['inpaint_mask_end_seconds'] == 5
    wave, sr = sf.read(result['audio_path'], always_2d=True)
    assert sr == 44100 and wave.shape == (44, 2)
    assert np.all(wave[:, 0] == .125) and np.all(wave[:, 1] == -.25)
    assert result['metadata']['operation'] == operation
    assert not {'modalities', 'target_modalities', 'classification_basis'} & result['metadata'].keys()
    assert result['metadata']['model'] == 'medium' and result['metadata']['revision'] is None


def test_pe_rejection_never_invokes_gpu(runtime, tmp_path, monkeypatch):
    from speech_agent.models.stable_audio.pe import StablePromptEnhancer
    def reject(*args): raise ValueError('Unsupported speech request')
    monkeypatch.setattr(StablePromptEnhancer, 'enhance', reject)
    engine, calls, _ = runtime
    with pytest.raises(ValueError, match='Unsupported speech'):
        engine.generate({'instruction': 'Say hello', 'operation': 'text_to_audio',
                         'target_duration': 3, 'seed': 0, 'output_dir': str(tmp_path), 'deepseek': {}})
    assert not calls


@pytest.mark.parametrize('changes', [
    {'instruction': ''}, {'instruction': '   '}, {'seed': -1}, {'seed': True},
    {'operation': 'other'}, {'operation': 'audio_to_audio', 'strength': .5},
    {'operation': 'inpaint', 'regions': [{'start': 0, 'end': 1}]},
    {'operation': 'continuation'}, {'target_duration': 381}, {'target_duration': float('nan')},
])
def test_invalid_requests_stop_before_pe_or_inference(runtime, tmp_path, monkeypatch, changes):
    from speech_agent.models.stable_audio.pe import StablePromptEnhancer
    def unexpected(*args): raise AssertionError('PE must not see invalid controls')
    monkeypatch.setattr(StablePromptEnhancer, 'enhance', unexpected)
    engine, calls, _ = runtime
    with pytest.raises(ValueError):
        engine.generate({'instruction': 'Rain', 'operation': 'text_to_audio', 'target_duration': 3,
                         'seed': 0, 'output_dir': str(tmp_path), 'deepseek': {}, **changes})
    assert not calls


def test_two_requests_keep_model_and_create_distinct_outputs(runtime, tmp_path):
    engine, calls, source = runtime
    original_model = engine.model
    request = {'instruction': 'Rain', 'operation': 'text_to_audio', 'target_duration': 3,
               'seed': 0, 'output_dir': str(tmp_path), 'deepseek': {}}
    generated = engine.generate(request)
    edited = engine.generate({**request, 'operation': 'audio_to_audio', 'target_duration': 2,
                              'source_path': str(source), 'strength': .2})
    assert engine.model is original_model and len(calls) == 2
    assert generated['audio_path'] != edited['audio_path']
    assert Path(generated['audio_path']).is_file() and Path(edited['audio_path']).is_file()


@pytest.mark.parametrize('steps', [0, -1, 1.5, True])
def test_invalid_steps_stop_before_pe(runtime, tmp_path, monkeypatch, steps):
    from speech_agent.models.stable_audio.pe import StablePromptEnhancer
    def unexpected(*args): raise AssertionError('PE must not see invalid controls')
    monkeypatch.setattr(StablePromptEnhancer, 'enhance', unexpected)
    engine, calls, _ = runtime
    engine.config['steps'] = steps
    with pytest.raises(ValueError, match='steps'):
        engine.generate({'instruction': 'Rain', 'operation': 'text_to_audio', 'target_duration': 3,
                         'seed': 0, 'output_dir': str(tmp_path), 'deepseek': {}})
    assert not calls


def test_overlong_prompt_rejected_before_official_silent_truncation(runtime, tmp_path):
    engine, calls, _ = runtime
    def tokenize(prompts, **kwargs):
        assert kwargs['truncation'] is False and kwargs['padding'] is False
        return {'input_ids': [list(range(257))]}
    engine.text_conditioner.tokenizer = tokenize
    with pytest.raises(ValueError, match='token'):
        engine.generate({'instruction': 'Rain', 'operation': 'text_to_audio', 'target_duration': 3,
                         'seed': 0, 'output_dir': str(tmp_path), 'deepseek': {}})
    assert not calls


def test_request_uses_startup_pe_rules_without_rereading_file(runtime, tmp_path):
    engine, calls, _ = runtime
    engine.config['pe_config'] = str(tmp_path / 'removed-after-startup.json')
    result = engine.generate({'instruction': 'Rain', 'operation': 'text_to_audio', 'target_duration': 3,
                              'seed': 0, 'output_dir': str(tmp_path), 'deepseek': {}})
    assert 'modalities' not in result['metadata'] and len(calls) == 1


def test_startup_uses_local_t5_and_initializes_hidden_encoder_once(tmp_path, monkeypatch):
    from speech_agent.models.stable_audio.runtime import StableAudioRuntime
    t5 = tmp_path / 't5'; t5.mkdir()
    checkpoint = tmp_path / 'medium.safetensors'; checkpoint.touch()
    config_file = tmp_path / 'model.json'
    config_file.write_text(json.dumps({'sample_size': 16777216, 'sample_rate': 44100, 'audio_channels': 2,
        'model': {'conditioning': {'configs': [{'type': 't5gemma', 'id': 'prompt',
            'config': {'repo_id': 'remote/repo', 'subfolder': 't5', 'max_length': 256}}]}}}))
    loads = []; moves = []
    class Encoder:
        def to(self, device): moves.append(device); return self
        def eval(self): return self
    text = SimpleNamespace(model=Encoder(), proj_out=Encoder(), _device_initialized=False)
    model = SimpleNamespace(conditioner=SimpleNamespace(conditioners={'prompt': text}))
    def load(config, ckpt, **kwargs): loads.append((config, ckpt, kwargs)); return model
    def wrapper(model, config, device, half): return SimpleNamespace(model=model)
    monkeypatch.setitem(sys.modules, 'stable_audio_3', SimpleNamespace(StableAudioModel=wrapper))
    monkeypatch.setitem(sys.modules, 'stable_audio_3.loading_utils', SimpleNamespace(load_diffusion_cond=load))
    engine = StableAudioRuntime({'config': str(config_file), 'checkpoint': str(checkpoint),
        't5_path': str(t5), 'device': 'cuda:3', 'dtype': 'fp16', 'offline': True,
        'pe_config': str(Path(__file__).parents[1] / 'resources/prompts/stable_audio_pe.json')})
    settings = loads[0][0]['model']['conditioning']['configs'][0]['config']
    assert settings == {'model_path': str(t5), 'max_length': 256}
    assert loads[0][2] == {'device': 'cuda:3', 'model_half': True}
    assert moves == ['cuda:3', 'cuda:3'] and text._device_initialized
    assert len(loads) == 1 and engine.model.model is model
    assert json.loads(config_file.read_text())['model']['conditioning']['configs'][0]['config']['repo_id'] == 'remote/repo'
