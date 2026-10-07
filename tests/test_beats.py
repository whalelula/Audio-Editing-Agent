import importlib
import sys
import threading
import time

import pytest


def api():
    return importlib.import_module('speech_agent.perception.beats')


def worker_api():
    return importlib.import_module('speech_agent.perception.beat_worker')


def test_beats_are_estimates_with_seconds_and_median_tempo():
    result = worker_api().summarize([.25, .75, 1.25, 2.25], [.25, 2.25], 3)
    assert result['beats_seconds'] == [.25, .75, 1.25, 2.25]
    assert result['downbeats_seconds'] == [.25, 2.25]
    assert result['estimated_bpm'] == 120
    assert result['duration_seconds'] == 3
    assert result['metadata']['ground_truth'] is False
    assert result['metadata']['method'] == 'model_estimate'


@pytest.mark.parametrize('beats,downbeats', [
    ([float('nan')], []), ([-.1], []), ([4], []), ([.5, .5], []),
    ([1, .5], []), ([.5, 1], [1, .5]), ([.5, 1], [.75]),
])
def test_invalid_model_timestamps_are_rejected(beats, downbeats):
    with pytest.raises(ValueError):
        worker_api().summarize(beats, downbeats, 3)


def test_tempo_is_unknown_with_fewer_than_two_beats():
    assert worker_api().summarize([], [], 1)['estimated_bpm'] is None
    assert worker_api().summarize([.5], [.5], 1)['estimated_bpm'] is None


def test_missing_configuration_is_lazy_and_clear():
    module = api()
    client = module.BoundedBeatPerception({})
    try:
        with pytest.raises(module.PerceptionError, match='beats.checkpoint'):
            client.analyze('music.wav')
    finally:
        client.close()


def configured_client(tmp_path, **extra):
    checkpoint = tmp_path / 'local.ckpt'
    checkpoint.write_bytes(b'test-checkpoint')
    return api().BoundedBeatPerception({'python': sys.executable,
        'checkpoint': str(checkpoint), **extra})


def test_worker_environment_does_not_change_parent(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2')
    client = configured_client(tmp_path)
    assert client._worker.env['CUDA_VISIBLE_DEVICES'] == ''
    assert client._worker.env['OMP_NUM_THREADS'] == '4'
    import os
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '2'
    client.close()


def test_actual_worker_error_is_returned(tmp_path):
    module = api()
    client = configured_client(tmp_path, timeout_seconds=10)
    try:
        with pytest.raises(module.PerceptionError, match='missing.wav'):
            client.analyze(tmp_path / 'missing.wav')
    finally:
        client.close()
    assert client._worker.process is None


def slow_client(tmp_path, timeout):
    module = api()
    script = tmp_path / 'slow.py'
    script.write_text('import sys,time\nfor line in sys.stdin:\n time.sleep(30)\n')
    client = configured_client(tmp_path, timeout_seconds=timeout)
    client._worker = module.JsonlWorker([sys.executable, str(script)], timeout=timeout)
    return client


def test_deadline_kills_inference(tmp_path):
    module = api()
    client = slow_client(tmp_path, .1)
    start = time.monotonic()
    try:
        with pytest.raises(module.PerceptionError, match='deadline'):
            client.analyze('music.wav')
        assert time.monotonic() - start < 3
        assert client._worker.process is None
    finally:
        client.close()


def test_cancel_interrupts_inflight_and_prevents_restart(tmp_path):
    module = api()
    client = slow_client(tmp_path, 30)
    errors = []
    def run():
        try:
            client.analyze('music.wav')
        except module.PerceptionError as exc:
            errors.append(str(exc))
    thread = threading.Thread(target=run)
    thread.start()
    try:
        deadline = time.monotonic() + 3
        while client._worker.process is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert client._worker.process is not None
        client.cancel()
        thread.join(3)
        assert not thread.is_alive()
        assert errors and 'cancel' in errors[0].lower()
        assert client._worker.process is None
        with pytest.raises(module.PerceptionError, match='cancel'):
            client.analyze('music.wav')
    finally:
        client.close()
        thread.join(3)


@pytest.mark.parametrize('timeout', [0, -1, float('inf'), float('nan')])
def test_invalid_deadline_is_rejected(timeout):
    with pytest.raises(ValueError, match='positive and finite'):
        api().BoundedBeatPerception({'timeout_seconds': timeout})
