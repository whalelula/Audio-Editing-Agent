"""Public capability and optional beat observation contracts."""
import pytest

from speech_agent.configuration.loader import validate_settings
from speech_agent.execution.catalogue import selected_tools
from speech_agent.perception.errors import PerceptionError
from test_omni_lens import service


def test_beat_configuration_controls_availability():
    assert 'omni_measure' in selected_tools({})
    assert 'omni_beats' not in selected_tools({})
    cfg = {'beats': {'python': '/python', 'checkpoint': '/weights.ckpt', 'timeout_seconds': 60}}
    validate_settings(cfg)
    assert 'omni_beats' in selected_tools(cfg)


def test_measurement_has_no_qwen_or_playback_side_effects(service):
    before = service.project.snapshot()
    value = service.call('omni_measure', {'sample_id': service.project.original_sample_id})
    assert value['measurements']['duration_seconds'] == pytest.approx(.1)
    assert value['measurements']['rms'] == pytest.approx(.1)
    assert service.project.snapshot() == before
    assert not service.perception.calls


def test_beats_record_observation_and_release_local_worker(service, monkeypatch):
    import speech_agent.perception.beats as backend
    calls = []
    class Tracker:
        def __init__(self, cfg): calls.append(('init', cfg))
        def analyze(self, path):
            calls.append(('analyze', path))
            return {'beats_seconds': [0.02, 0.08], 'downbeats_seconds': [0.02], 'model': 'BeatThis'}
        def close(self): calls.append(('close',))
    monkeypatch.setattr(backend, 'BoundedBeatPerception', Tracker)
    service.config['beats'] = {'python': '/python', 'checkpoint': '/weights.ckpt'}
    before = service.project.snapshot()
    result = service.call('omni_beats', {'sample_id': service.project.original_sample_id})
    assert result['downbeats_seconds'] == [.02]
    assert result['coverage_seconds'] == pytest.approx(.1)
    assert result in service.context.state['observations']
    assert service.project.snapshot() == before
    assert not service.perception.calls
    service.close()
    assert calls[-1] == ('close',)


def test_cancellation_before_first_beat_client_prevents_late_inference(service, monkeypatch):
    import speech_agent.perception.beats as backend
    calls = []
    class Tracker:
        def __init__(self, cfg): calls.append('init')
        def analyze(self, path):
            calls.append('analyze')
            return {}
        def cancel(self): calls.append('cancel')
    monkeypatch.setattr(backend, 'BoundedBeatPerception', Tracker)
    resolve = service.omni.resolve
    def resolve_and_cancel(*args):
        result = resolve(*args)
        service.cancel()
        return result
    monkeypatch.setattr(service.omni, 'resolve', resolve_and_cancel)
    service.config['beats'] = {'python': '/python', 'checkpoint': '/weights.ckpt'}
    with pytest.raises(PerceptionError, match='cancelled'):
        service.call('omni_beats', {'sample_id': service.project.original_sample_id})
    assert 'analyze' not in calls
    assert not service.context.state['observations']
