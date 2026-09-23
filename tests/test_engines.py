"""Contract tests use a real JSONL child, without loading GPU models."""
import importlib
import json
import os
import sys
import time
from pathlib import Path

import pytest


def api():
    try:
        return importlib.import_module('speech_agent.engines')
    except ModuleNotFoundError:
        pytest.fail('engine implementation is absent')


def child(tmp_path):
    path = tmp_path / 'child.py'
    path.write_text('''import json, os, sys, time
for line in sys.stdin:
    request = json.loads(line)
    if request.get("sleep"):
        time.sleep(request["sleep"])
    if request.get("crash"):
        sys.exit(3)
    print(json.dumps({"id": request["id"], "ok": not request.get("fail"),
                     "result": {"pid": os.getpid(), "echo": request},
                     "error": "model failed"}), flush=True)
''')
    return path


def test_worker_reuses_process_and_preserves_unicode(tmp_path):
    Worker = api().JsonlWorker
    with Worker([sys.executable, str(child(tmp_path))], timeout=2, log_path=tmp_path / 'worker.log') as worker:
        first = worker.request({'instruction': '改变语气'})
        second = worker.request({'instruction': '第二句'})
        assert first['pid'] == second['pid']
        assert first['echo']['instruction'] == '改变语气'


def test_worker_timeout_kills_and_next_request_restarts(tmp_path):
    module = api()
    with module.JsonlWorker([sys.executable, str(child(tmp_path))], timeout=.2,
                            log_path=tmp_path / 'worker.log') as worker:
        old = worker.request({})['pid']
        with pytest.raises(module.EngineTimeout):
            worker.request({'sleep': 2})
        assert worker.request({})['pid'] != old


def test_worker_crash_and_model_error_are_explicit(tmp_path):
    module = api()
    with module.JsonlWorker([sys.executable, str(child(tmp_path))], timeout=2,
                            log_path=tmp_path / 'worker.log') as worker:
        with pytest.raises(module.EngineError, match='model failed'):
            worker.request({'fail': True})
        with pytest.raises(module.EngineError):
            worker.request({'crash': True})
        assert worker.request({})['pid'] > 0


def test_edit_validates_transcript_and_credentials_before_model_start(tmp_path, monkeypatch):
    module = api()
    source = tmp_path / 'source.wav'
    source.write_bytes(b'untouched')
    monkeypatch.delenv('SPEECH_TEST_KEY', raising=False)
    manager = module.EngineManager({'deepseek': {'api_key_env': 'SPEECH_TEST_KEY'}})
    with pytest.raises(ValueError, match='transcript'):
        manager.edit(str(source), 'Change word', str(tmp_path))
    with pytest.raises(module.EngineError, match='SPEECH_TEST_KEY'):
        manager.edit(str(source), 'Change word', str(tmp_path), transcript='hello')
    assert source.read_bytes() == b'untouched'
    assert not manager.workers


def test_manager_rejects_missing_source_before_spawning(tmp_path):
    module = api()
    manager = module.EngineManager({})
    with pytest.raises(FileNotFoundError):
        manager.separate(str(tmp_path / 'missing.wav'), 'speech', str(tmp_path))
    assert not manager.workers


@pytest.mark.parametrize('operation', ['delete_assets', 'smoke_generate'])
def test_worker_rejects_unknown_operation_without_loading_models(tmp_path, operation):
    module = api()
    script = Path(module.__file__).with_name('worker.py')
    with module.JsonlWorker([sys.executable, str(script), 'auk'], timeout=2,
                            log_path=tmp_path / 'worker.log') as worker:
        with pytest.raises(module.EngineError, match='Unsupported operation'):
            worker.request({'op': operation})


def test_acoustic_pe_task_cannot_reach_generation():
    try:
        runtime = importlib.import_module('speech_agent.engines.runtime')
    except ModuleNotFoundError:
        pytest.fail('runtime implementation is absent')
    for task in ['speed_edit', 'volume_edit', 'pitch_edit']:
        with pytest.raises(ValueError, match='planning'):
            runtime.validate_edit_task(task)
    runtime.validate_edit_task('content_edit')
    runtime.validate_edit_task('emotion_edit')


def test_generated_audio_saved_as_new_float_asset(tmp_path):
    import numpy as np
    import soundfile as sf
    try:
        runtime = importlib.import_module('speech_agent.engines.runtime')
    except ModuleNotFoundError:
        pytest.fail('runtime implementation is absent')
    first = runtime.save_wave(np.array([0., 1.5, -.2], dtype=np.float32), 24000, tmp_path, 'edited')
    second = runtime.save_wave(np.array([.1, .2], dtype=np.float32), 24000, tmp_path, 'edited')
    assert first != second
    data, rate = sf.read(first)
    assert rate == 24000
    assert data[1] == 1.5
    assert sf.info(first).subtype == 'FLOAT'


def test_offline_auk_diagnostic_uses_real_generation_and_marks_pe_untested(tmp_path, monkeypatch):
    import runpy
    from types import SimpleNamespace
    import numpy as np
    import soundfile as sf
    from speech_agent.engines.runtime import AukRuntime

    source = tmp_path / 'source.wav'
    sf.write(source, [.1, -.2], 24000, subtype='FLOAT')
    original = source.read_bytes()

    def generate(messages, **kwargs):
        assert messages[0]['content'][1]['audio'] == str(source)
        assert kwargs == {'audio': str(source), 'gen_seconds': None, 'seed': 7,
                          'nfe': 2, 'cfg_strength': 2.0}
        return np.array([.3, -.4], dtype='float32'), 24000

    def init(self, config):
        self.config = config
        self.model = SimpleNamespace(generate=generate)

    monkeypatch.setattr(AukRuntime, '__init__', init)
    helper = runpy.run_path(str(Path(__file__).parent / 'helpers/auk_diagnostic.py'))
    result = helper['generate']({'config': {'checkpoint': 'fixture', 'nfe': 2},
        'source_path': str(source), 'instruction': 'Make the speech happy.',
        'output_dir': str(tmp_path), 'seed': 7})
    actual, rate = sf.read(result['edited_path'])
    np.testing.assert_allclose(actual, [.3, -.4])
    assert rate == 24000
    assert result['metadata']['pe']['status'] == 'not_tested'
    assert source.read_bytes() == original


def test_diagnostic_process_sanitizes_errors_and_native_stdout(tmp_path, monkeypatch):
    module = api()
    source = tmp_path / 'repo/src/auk/infer/infer_auk.py'
    source.parent.mkdir(parents=True)
    source.write_text('''import os
class AukInfer:
    def __init__(self, **kwargs):
        os.write(1, b"native model output\\n")
        raise RuntimeError(os.environ["DIAGNOSTIC_TEST_TOKEN"])
''')
    secret = 'private-diagnostic-token'
    monkeypatch.setenv('DIAGNOSTIC_TEST_TOKEN', secret)
    log = tmp_path / 'diagnostic.log'
    helper = Path(__file__).parent / 'helpers/auk_diagnostic.py'
    with module.JsonlWorker([sys.executable, str(helper)], timeout=2, log_path=log) as worker:
        with pytest.raises(module.EngineError, match=r'RuntimeError: \[REDACTED\]'):
            worker.request({'config': {'repo': str(tmp_path / 'repo'), 'config': 'unused',
                'checkpoint': 'unused', 'qwen_path': 'unused', 'device': 'cpu'},
                'deepseek': {'api_key_env': 'DIAGNOSTIC_TEST_TOKEN'}})
    assert 'native model output' in log.read_text()
    assert secret not in log.read_text()


def test_smoke_refuses_existing_results_without_overwriting(tmp_path):
    import subprocess
    result = tmp_path / 'report-auk.json'
    result.write_text('existing evidence')
    script = Path(__file__).parents[1] / 'scripts/smoke_engines.py'
    process = subprocess.run([sys.executable, str(script), '--audio', 'unused.wav',
                              '--output-dir', str(tmp_path)], capture_output=True, text=True)
    assert process.returncode == 2
    assert '--output-dir must be empty' in process.stderr
    assert result.read_text() == 'existing evidence'


def test_judge_loading_does_not_import_unrelated_eval_metrics(tmp_path):
    runtime = importlib.import_module('speech_agent.engines.runtime')
    metrics = tmp_path / 'eval' / 'metrics'
    metrics.mkdir(parents=True)
    (metrics / '__init__.py').write_text("raise RuntimeError('unrelated metrics must not load')\n")
    (metrics / 'judge.py').write_text('class Judge:\n    marker = 7\n')
    assert runtime.load_sam_judge(tmp_path).marker == 7


def test_cancel_interrupts_inflight_worker_promptly_and_next_request_restarts(tmp_path):
    import threading
    module = api()
    worker = module.JsonlWorker([sys.executable, str(child(tmp_path))], timeout=8,
                               log_path=tmp_path / 'worker.log')
    old_pid = worker.request({})['pid']
    failure = []
    started = threading.Event()

    def blocked_request():
        started.set()
        try:
            worker.request({'sleep': 3})
        except module.EngineError as exc:
            failure.append(exc)

    thread = threading.Thread(target=blocked_request)
    thread.start()
    started.wait(1)
    time.sleep(.1)
    before = time.monotonic()
    worker.close()
    elapsed = time.monotonic() - before
    thread.join(timeout=1)
    assert elapsed < 1, 'shutdown must interrupt inference, not wait for its timeout'
    assert not thread.is_alive()
    assert failure, 'interrupted inference must not be reported as success'
    assert worker.request({})['pid'] != old_pid
    worker.close()


def test_manager_cancel_stops_every_live_worker(tmp_path):
    module = api()
    manager = module.EngineManager({})
    for key in ('sam', 'auk'):
        manager.workers[key] = module.JsonlWorker([sys.executable, str(child(tmp_path))], timeout=2,
                                                 log_path=tmp_path / f'{key}.log')
        manager.workers[key].request({})
    processes = [worker.process for worker in manager.workers.values()]
    manager.cancel()
    assert all(process.poll() is not None for process in processes)
    manager.close()


def test_cancel_also_rejects_requests_already_queued_behind_inference(tmp_path):
    import threading
    module = api()
    worker = module.JsonlWorker([sys.executable, str(child(tmp_path))], timeout=5,
                               log_path=tmp_path / 'worker.log')
    worker.request({})
    errors, results = [], []

    def invoke(payload):
        try:
            results.append(worker.request(payload))
        except module.EngineError as exc:
            errors.append(exc)

    active = threading.Thread(target=invoke, args=({'sleep': 3},))
    queued = threading.Thread(target=invoke, args=({},))
    active.start()
    time.sleep(.05)
    queued.start()
    time.sleep(.05)
    worker.cancel()
    active.join(1)
    queued.join(1)
    worker.close()
    assert not active.is_alive() and not queued.is_alive()
    assert len(errors) == 2
    assert not results


def test_manager_cancel_prevents_delayed_tool_from_starting_a_new_engine():
    module = api()
    manager = module.EngineManager({})
    manager.cancel()
    with pytest.raises(module.EngineError, match='cancel'):
        manager._worker('auk')
    assert not manager.workers


def test_worker_close_allows_large_model_resources_to_finish_reaping(tmp_path, monkeypatch):
    import io
    import signal
    import subprocess
    module = importlib.import_module('speech_agent.engines.manager')
    signals = []

    class SlowReapingProcess:
        pid = 12345
        stdin = io.StringIO()
        stdout = io.StringIO()
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            # A killed large model can need more than one second to free its memory.
            if not signals or signals[-1] != signal.SIGKILL or timeout < 2:
                raise subprocess.TimeoutExpired('large-model-worker', timeout)
            self.returncode = -signal.SIGKILL
            return self.returncode

    monkeypatch.setattr(module.os, 'killpg', lambda pid, sig: signals.append(sig))
    worker = module.JsonlWorker(['unused'], log_path=tmp_path / 'worker.log')
    process = SlowReapingProcess()
    worker.process = process
    worker._log = io.StringIO()
    log = worker._log
    worker.close()
    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert process.poll() is not None and worker.process is None
    assert process.stdin.closed and process.stdout.closed and log.closed


def test_engine_traceback_redaction_keeps_debug_frames_and_hides_configured_keys():
    import traceback
    try:
        errors = importlib.import_module('speech_agent.engines.errors')
    except ModuleNotFoundError:
        pytest.fail('engine error sanitizer is absent')
    secret = 'private-test-token-012345'
    custom_secret = 'custom-test-token-67890'
    try:
        raise RuntimeError(f'Upstream API rejected {secret}; authorization={custom_secret}')
    except RuntimeError as exc:
        original = traceback.format_exc()
        cleaned = errors.redact_secrets(original, {'deepseek': {'api_key_env': 'PRIVATE_PE_TOKEN'}},
                                         {'DEEPSEEK_API_KEY': secret, 'PRIVATE_PE_TOKEN': custom_secret})
        assert secret not in cleaned and custom_secret not in cleaned
        assert cleaned.count('[REDACTED]') == 2
        assert 'Traceback (most recent call last)' in cleaned
        assert 'RuntimeError: Upstream API rejected' in cleaned
        assert 'test_engine_traceback_redaction' in cleaned
        assert errors.redact_secrets(str(exc), {}, {}) == str(exc)


def test_sam_overrides_do_not_require_local_fork(tmp_path):
    from speech_agent.engines.sam_runtime import sam_overrides
    (tmp_path/'config.json').write_text(json.dumps({'text_encoder':{'dim':768,'name':'t5-base'},'vision_encoder':{'dim':1024,'batch_size':300}}))
    result=sam_overrides(str(tmp_path),'/weights/t5')
    assert result['text_encoder']=={'dim':768,'name':'/weights/t5'}
    assert result['vision_encoder']['batch_size']==1
    assert result['text_ranker'] is None and result['visual_ranker'] is None and result['span_predictor'] is None
