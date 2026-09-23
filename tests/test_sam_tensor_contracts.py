"""Run with the SAM interpreter: real tensors/files, stub only expensive models."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
torch = pytest.importorskip("torch", reason="SAM tensor contracts require the SAM Conda environment")

from speech_agent.engines.sam_runtime import SamRuntime, decode_sequentially


def fixture_runtime(tmp_path):
    source = tmp_path/'source.wav'
    sf.write(source, np.array([.1, .2, .3], dtype='float32'), 48000, subtype='FLOAT')
    engine = SamRuntime.__new__(SamRuntime)
    engine.config = {'checkpoint':'fixture'}
    engine.candidate_count = 8
    engine.predict_spans = True
    engine.processor = SimpleNamespace(audio_sampling_rate=48000)
    engine.model = SimpleNamespace(cpu=lambda: None)
    engine._release = lambda: None
    calls = []
    anchors = [['+', 0., 3/48000]]
    def predict(wave, description, seed):
        calls.append(('span', seed))
        return anchors
    def generate(wave, description, spans, seed):
        assert spans == anchors and wave.shape == (1, 3)
        calls.append(('generate', seed))
        return torch.tensor([seed, seed, seed, 9.]), torch.tensor([-seed, -seed, -seed, 9.])
    def score(wave, description, records, sr):
        calls.append(('score', len(records)))
        for r in records:
            r['clap_score'] = .9 if r['index'] == 0 else .7 if r['index'] == 3 else .1
            r['scores'] = {'JudgeOverall': [4. if r['index'] == 3 else 1.]}
    engine._predict_anchors = predict
    engine._generate_candidate = generate
    engine._score_candidates = score
    request = dict(source_path=str(source), description='speech', seed=0, output_dir=str(tmp_path/'output'))
    return engine, request, calls


def test_full_orchestration_spans_once_eight_candidates_and_same_pair(tmp_path):
    engine, request, calls = fixture_runtime(tmp_path)
    result = engine.separate(request)
    assert calls == [('span', 0)] + [('generate', i) for i in range(8)] + [('score', 8)]
    assert result['metadata']['selected_candidate'] == 3
    np.testing.assert_array_equal(sf.read(result['target_path'])[0], [3., 3., 3.])
    np.testing.assert_array_equal(sf.read(result['residual_path'])[0], [-3., -3., -3.])
    assert len(list((tmp_path/'output').glob('candidate-*/*.wav'))) == 16
    assert Path(result['trace_path']).is_file()
    second = engine.separate(request)
    assert result['trace_path'] != second['trace_path']
    assert Path(result['target_path']).is_file()


def test_generation_failure_does_not_reduce_candidate_count_or_score(tmp_path):
    engine, request, calls = fixture_runtime(tmp_path)
    old = engine._generate_candidate
    def fail(wave, desc, spans, seed):
        if seed == 2:
            raise RuntimeError('model failure')
        return old(wave, desc, spans, seed)
    engine._generate_candidate = fail
    with pytest.raises(RuntimeError, match='model failure'):
        engine.separate(request)
    assert not any(c[0] == 'score' for c in calls)
    assert not list((tmp_path/'output').glob('separation-*.json'))


def test_ranker_failure_does_not_return_first_candidate(tmp_path):
    engine, request, calls = fixture_runtime(tmp_path)
    def fail(*args):
        raise RuntimeError('judge unavailable')
    engine._score_candidates = fail
    with pytest.raises(RuntimeError, match='judge unavailable'):
        engine.separate(request)
    assert len([c for c in calls if c[0] == 'generate']) == 8
    assert not list((tmp_path/'output').glob('separation-*.json'))


def test_sequential_decode_preserves_stream_order_and_restores_device_on_failure():
    transformer = torch.nn.Linear(2, 2)
    features = torch.arange(12).reshape(2, 2, 3)
    calls = []
    def decode(x):
        calls.append(x.shape[0])
        return x * 2
    result = decode_sequentially(decode, features, transformer=transformer)
    assert calls == [1, 1]
    assert torch.equal(result, features*2)
    before = next(transformer.parameters()).device
    def fail(x):
        raise RuntimeError('decode failed')
    with pytest.raises(RuntimeError, match='decode failed'):
        decode_sequentially(fail, features, transformer=transformer)
    assert next(transformer.parameters()).device == before
