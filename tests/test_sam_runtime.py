"""SAM inference policy tests; heavy tensor/model checks run in the SAM environment."""
import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def api():
    try:
        return importlib.import_module('speech_agent.engines.sam_runtime')
    except ModuleNotFoundError:
        pytest.fail('SAM multi-candidate runtime is absent')


def test_selection_uses_combined_score_and_keeps_pair(tmp_path):
    m = api()
    records = []
    for i, (clap, judge) in enumerate([(0.9, 1.), (.7, 4.)]):
        records.append(dict(index=i, target_path=f'target-{i}', residual_path=f'residual-{i}',
                            clap_score=clap, scores={'JudgeOverall': [judge]}))
    chosen = m.select_candidate(records)
    assert chosen['target_path'] == 'target-1'
    assert chosen['residual_path'] == 'residual-1'
    assert chosen['combined_score'] == 7.5


def test_ties_preserve_first_candidate():
    records = [dict(index=i, clap_score=.5, scores={'JudgeOverall': [3.]}) for i in range(2)]
    assert api().select_candidate(records)['index'] == 0


@pytest.mark.parametrize('clap,judge', [(np.nan, 3.), (.5, np.inf), (.5, np.nan)])
def test_invalid_scores_cannot_silently_select_a_candidate(clap, judge):
    with pytest.raises(ValueError, match='finite'):
        api().select_candidate([dict(clap_score=clap, scores={'JudgeOverall': [judge]})])


def test_empty_candidate_set_fails():
    with pytest.raises(ValueError, match='candidate'):
        api().select_candidate([])


def test_seed_schedule_is_reproducible_and_distinct():
    m = api()
    a = m.request_seeds(2**32 - 2, 8)
    assert a == m.request_seeds(2**32 - 2, 8)
    assert len(set(a['generate'])) == 8
    assert len(set(a['clap'])) == 8
    assert all(0 <= x < 2**32 for x in a['generate'] + a['clap'])
    assert a != m.request_seeds(42, 8)


def test_span_model_is_restored_in_overrides(tmp_path):
    (tmp_path/'config.json').write_text(json.dumps({'text_encoder': {'dim':768, 'name':'t5-base'}}))
    result = api().sam_overrides(str(tmp_path), '/weights/t5', '/weights/span')
    assert result['span_predictor'] == '/weights/span'
    # Ranking happens outside upstream's batched generation to fit 24 GB GPUs.
    assert result['text_ranker'] is None


def test_saved_candidate_preserves_float_peak_and_only_trims_padding(tmp_path):
    m = api()
    paths = m.save_candidate(np.array([0., 1.5, -.4, 8.], dtype='float32'),
                             np.array([.1, -.2, .3, 9.], dtype='float32'),
                             48000, 3, tmp_path)
    a, sr = sf.read(paths['target_path'], dtype='float32')
    b, _ = sf.read(paths['residual_path'], dtype='float32')
    np.testing.assert_array_equal(a, [0., np.float32(1.5), np.float32(-.4)])
    np.testing.assert_array_equal(b, np.array([.1, -.2, .3], dtype='float32'))
    assert sr == 48000 and sf.info(paths['target_path']).subtype == 'FLOAT'
    assert paths['trimmed_model_padding_frames'] == [1, 1]
    with pytest.raises(ValueError, match='shorter'):
        m.save_candidate(np.zeros(2), np.zeros(3), 48000, 3, tmp_path)


def test_existing_candidate_files_are_not_overwritten(tmp_path):
    m = api()
    first = m.save_candidate(np.ones(3), np.zeros(3), 48000, 3, tmp_path)
    second = m.save_candidate(np.zeros(3), np.ones(3), 48000, 3, tmp_path)
    assert first['target_path'] != second['target_path']
    np.testing.assert_array_equal(sf.read(first['target_path'])[0], np.ones(3))


def test_trace_files_are_unique_with_reused_output_directory(tmp_path):
    m = api()
    first = m.save_trace({'selected_candidate': 0}, tmp_path)
    second = m.save_trace({'selected_candidate': 1}, tmp_path)
    assert first != second
    assert json.loads(Path(first).read_text())['selected_candidate'] == 0
    assert json.loads(Path(second).read_text())['selected_candidate'] == 1


def test_clap_loader_constructs_on_cpu_before_loading_checkpoint(monkeypatch):
    # Heavy library boundary only: catch the upstream implicit cuda:0 allocation.
    from types import SimpleNamespace, ModuleType
    import sys
    m = api()
    calls = []
    class FakeClap:
        def __init__(self, **kwargs):
            calls.append(('construct', kwargs))
            self.model = SimpleNamespace(load_state_dict=lambda state: calls.append(('state', state)))
        def eval(self):
            return self
    class FakeRanker:
        def __init__(self, *args, **kwargs):
            raise AssertionError('Do not invoke upstream constructor with implicit GPU')
    monkeypatch.setitem(sys.modules, 'laion_clap', SimpleNamespace(CLAP_Module=FakeClap))
    monkeypatch.setitem(sys.modules, 'laion_clap.training', SimpleNamespace(data='official-data'))
    monkeypatch.setitem(sys.modules, 'sam_audio', ModuleType('sam_audio'))
    monkeypatch.setitem(sys.modules, 'sam_audio.ranking', ModuleType('sam_audio.ranking'))
    monkeypatch.setitem(sys.modules, 'sam_audio.ranking.clap', SimpleNamespace(ClapRanker=FakeRanker))
    def fake_load(path, **kwargs):
        calls.append(('load', path, kwargs))
        return {'state_dict': {'module.weight': 7, 'module.text_branch.embeddings.position_ids': 8}}
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(load=fake_load, nn=SimpleNamespace(Module=SimpleNamespace(__init__=lambda self: None))))
    ranker = m.load_clap_ranker('/weights/clap.pt')
    assert calls[0] == ('construct', {'enable_fusion': False, 'amodel': 'HTSAT-tiny', 'device': 'cpu'})
    assert calls[1] == ('load', '/weights/clap.pt', {'map_location': 'cpu', 'weights_only': False})
    assert calls[2] == ('state', {'weight': 7})
    assert isinstance(ranker, FakeRanker)
