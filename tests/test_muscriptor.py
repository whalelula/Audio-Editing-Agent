"""Excerpt contract, official event lifecycle, and lazy local backend boundaries."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np
import pytest
import soundfile as sf


def muscriptor_test_paths(root=None):
    """Optional upstream dependencies follow the installation, with test overrides."""
    from speech_agent.installation import read_record, select_runtime
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    record = select_runtime(None, {}, root)/'installation.json'
    installed = read_record(record).get('engines', {}).get('muscriptor', {}) if record.is_file() else {}
    python = os.environ.get('MUSCRIPTOR_TEST_PYTHON') or installed.get('python')
    source = os.environ.get('MUSCRIPTOR_TEST_SOURCE') or installed.get('repo')
    return (Path(python) if python else None, Path(source) if source else None)


def test_upstream_test_dependencies_follow_recorded_runtime_and_explicit_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv('MUSCRIPTOR_TEST_PYTHON', raising=False)
    monkeypatch.delenv('MUSCRIPTOR_TEST_SOURCE', raising=False)
    runtime = tmp_path/'selected-runtime'
    runtime.mkdir()
    (tmp_path/'.runtime').mkdir()
    (tmp_path/'.runtime/runtime-path').write_text(str(runtime))
    (runtime/'installation.json').write_text(json.dumps({'engines': {'muscriptor': {
        'python': str(tmp_path/'recorded-python'), 'repo': str(tmp_path/'recorded-source')}}}))
    assert muscriptor_test_paths(tmp_path) == (tmp_path/'recorded-python', tmp_path/'recorded-source')
    monkeypatch.setenv('MUSCRIPTOR_TEST_SOURCE', str(tmp_path/'override-source'))
    monkeypatch.setenv('MUSCRIPTOR_TEST_PYTHON', str(tmp_path/'override-python'))
    assert muscriptor_test_paths(tmp_path) == (tmp_path/'override-python', tmp_path/'override-source')


def test_absent_optional_upstream_installation_has_no_machine_specific_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv('MUSCRIPTOR_TEST_PYTHON', raising=False)
    monkeypatch.delenv('MUSCRIPTOR_TEST_SOURCE', raising=False)
    assert muscriptor_test_paths(tmp_path) == (None, None)


def runtime_module():
    try:
        return importlib.import_module('speech_agent.models.muscriptor.runtime')
    except ModuleNotFoundError:
        pytest.fail('MuScriptor backend is absent')


def start(index, onset, pitch=60, instrument='acoustic_piano'):
    return SimpleNamespace(index=index, start_time=onset, pitch=pitch, instrument=instrument)


def end(note, offset):
    return SimpleNamespace(start_event=note, end_time=offset)


def progress(completed, total):
    return SimpleNamespace(completed=completed, total=total)


def program(name):
    return {'acoustic_piano': 0, 'violin': 40}[name]


def test_event_reducer_keeps_ties_filters_tail_and_marks_only_synthetic_ends():
    module = runtime_module()
    tied = start(0, 4.79, 65)
    explicit = start(1, 11.1)
    fallback = start(2, 10.0, 70, 'violin')
    padded = start(3, 12.25)
    events = [progress(0, 3), tied, progress(1, 3), end(tied, 6.15),
              progress(2, 3), fallback, explicit, end(explicit, 12.25),
              padded, end(padded, 13.4), progress(3, 3), end(fallback, 10.01)]
    result = module.collect_events(iter(events), 12.0, program)
    assert result['completion_status'] == 'complete'
    assert result['coverage_seconds'] == 12.0
    notes = {n['note_id']: n for n in result['notes']}
    assert set(notes) == {'note-0', 'note-1', 'note-2'}
    assert notes['note-0'] == dict(note_id='note-0', pitch=65, start_seconds=4.79,
        end_seconds=6.15, instrument='acoustic_piano', program=0,
        is_drum=False, end_estimated=False)
    assert notes['note-1']['end_seconds'] == 12.0 and notes['note-1']['end_estimated']
    assert notes['note-2']['end_seconds'] == 10.01 and notes['note-2']['end_estimated']
    assert result['filtered_padded_starts'] == 1
    assert result['clipped_ends'] == 1
    assert result['synthetic_ends'] == 1
    assert result['warnings']


def test_strict_eos_failure_discloses_partial_and_only_completed_window_coverage():
    module = runtime_module()
    tied = start(0, 4.8)
    unfinished = start(1, 5.5)
    def events():
        yield progress(0, 2)
        yield tied
        yield progress(1, 2)
        yield unfinished
        raise RuntimeError('chunk 1 did not emit EOS within 2000 tokens')
    result = module.collect_events(events(), 9.0, program)
    assert result['completion_status'] == 'partial'
    assert result['coverage_seconds'] == 5.0
    assert result['error'] == 'chunk 1 did not emit EOS within 2000 tokens'
    assert result['notes'] == [dict(note_id='note-0', pitch=60, start_seconds=4.8,
        end_seconds=5.0, instrument='acoustic_piano', program=0,
        is_drum=False, end_estimated=True)]


def test_exhausted_stream_without_final_progress_is_partial_and_drums_are_synthetic():
    module = runtime_module()
    drum = start(0, .2, 36, 'drums')
    result = module.collect_events(iter([progress(0, 1), drum, end(drum, .21)]), 2, program)
    assert result['completion_status'] == 'partial' and result['coverage_seconds'] == 0
    assert result['notes'] == []
    result = module.collect_events(iter([progress(0, 1), drum, end(drum, .21), progress(1, 1)]), 2, program)
    assert result['notes'][0]['end_seconds'] == .25
    assert result['notes'][0]['is_drum'] and result['notes'][0]['end_estimated']


def test_music_client_needs_no_instruction_qwen_or_deepseek_and_validates_before_worker(tmp_path):
    from speech_agent.models.clients import EngineManager
    source = tmp_path/'source.wav'
    sf.write(source, np.zeros(160), 16000)
    manager = EngineManager({})
    # Remote request is the unavoidable service boundary; the real client does
    # path, duration and instrument validation before invoking it.
    manager.workers['muscriptor'] = SimpleNamespace(request=lambda args: args)
    method = getattr(manager, 'music_transcribe', None)
    assert method is not None, 'Typed music analysis client is absent'
    payload = method(str(source), str(tmp_path/'out'), ['violin'])
    assert payload == dict(op='transcribe', source_path=str(source),
                           output_dir=str(tmp_path/'out'), instruments=['violin'])
    for instruments in ([], ['piano'], ['violin', 'violin'], 'violin'):
        with pytest.raises(ValueError, match='instruments'):
            method(str(source), str(tmp_path), instruments)
    long = tmp_path/'long.wav'
    sf.write(long, np.zeros(16000*30+1), 16000)
    with pytest.raises(ValueError, match='30'):
        method(str(long), str(tmp_path))


def test_registry_installs_only_explicit_analysis_engine_and_reports_unknown_weight_revision(tmp_path):
    from speech_agent.models.registry import enabled_engines, get_model, implementation
    from speech_agent.installation.planner import installation_models
    assert enabled_engines({}) == ('sam', 'auk', 'stable_audio', 'ace_step')
    spec = get_model('muscriptor')
    assert spec.operation == 'transcribe' and not spec.prompt_enhancement and spec.port == 18006
    assert [s.name for s in installation_models({'model_services': {'enabled': ['muscriptor']}})] == ['muscriptor']
    weights = tmp_path/'model.safetensors'
    weights.write_bytes(b'fixture')
    config = {'checkpoint': str(weights)}
    checks = implementation(spec.assets)(config)
    assert all(c['ok'] for c in checks)
    assert implementation(spec.provenance)(config, {}) == {
        'checkpoint': str(weights), 'repository': 'MuScriptor/muscriptor-large',
        'revision': None, 'provenance': 'local_checkpoint_download_revision_unknown'}


def test_runtime_loads_once_and_preserves_preprocessing_parameters_and_source(tmp_path):
    runtime_module()
    import os
    import subprocess
    source = tmp_path/'source.wav'
    audio = np.column_stack([np.ones(8000)*.1, -np.ones(8000)*.1]).astype('float32')
    sf.write(source, audio, 8000, subtype='FLOAT')
    original = source.read_bytes()
    weights = tmp_path/'model.safetensors'
    weights.write_bytes(b'fixture')
    python, repository = muscriptor_test_paths()
    if python is None or not python.is_file() or repository is None or not (repository/'muscriptor/utils/audio.py').is_file():
        pytest.skip('Optional MuScriptor interpreter/source absent; install it or set MUSCRIPTOR_TEST_PYTHON and MUSCRIPTOR_TEST_SOURCE')
    script = '''import json, sys
from pathlib import Path
from types import SimpleNamespace as NS
from speech_agent.models.muscriptor.runtime import MuScriptorRuntime
sys.path.insert(0, sys.argv[2])
from muscriptor.utils.audio import resample
import torch
loads, calls = [], []
last_audio = None
def transcribe(audio_input, **kwargs):
    global last_audio
    last_audio = audio_input
    tensor, rate = audio_input
    calls.append(dict(shape=list(tensor.shape), rate=rate, peak=tensor.abs().max().item(), kwargs=kwargs))
    note = NS(index=0, start_time=.1, pitch=60, instrument='acoustic_piano')
    return iter([NS(completed=0,total=1), note, NS(start_event=note,end_time=.7), NS(completed=1,total=1)])
model = NS(transcribe=transcribe, _program_for_instrument=lambda name:0)
def load_model(checkpoint, **kwargs):
    loads.append([checkpoint, kwargs])
    return model
sys.modules['muscriptor'] = NS(TranscriptionModel=NS(load_model=load_model))
root = Path(sys.argv[1])
instance = MuScriptorRuntime(dict(checkpoint=str(root/'model.safetensors'),device='cpu'))
lazy = not loads
instance.preload()
instance.preload()
result = instance.transcribe(dict(source_path=str(root/'source.wav'),output_dir=str(root/'output'),instruments=None))
sf = __import__('soundfile')
sf.write(root/'resample.wav', __import__('numpy').arange(4410,dtype='float32')/10000,44100,subtype='FLOAT')
instance.transcribe(dict(source_path=str(root/'resample.wav'),output_dir=str(root/'output2'),instruments=None))
expected = resample(torch.arange(4410,dtype=torch.float32).unsqueeze(0)/10000,44100,16000)
resample_match = torch.equal(last_audio[0],expected)
sf.write(root/'boundary.wav', __import__('numpy').zeros(220501,dtype='float32'),44100,subtype='FLOAT')
boundary = instance.transcribe(dict(source_path=str(root/'boundary.wav'),output_dir=str(root/'output3'),instruments=None))
print(json.dumps(dict(result=result,loads=loads,calls=calls,lazy=lazy,resample_match=resample_match,boundary=boundary)))
'''
    child = subprocess.run([str(python), '-c', script, str(tmp_path), str(repository)], capture_output=True, text=True, timeout=45)
    assert child.returncode == 0, child.stderr
    data = json.loads(child.stdout)
    assert data['lazy'] and data['loads'] == [[str(weights), {'device': 'cpu', 'dtype': 'float32'}]]
    call = data['calls'][0]
    assert call['rate'] == 16000 and call['shape'] == [1, 16000] and call['peak'] == 0
    assert call['kwargs'] == dict(batch_size=1, cfg_coef=1.0, use_sampling=False,
                         no_eos_is_ok=False, prelude_forcing=True, instruments=None)
    assert data['resample_match'], 'Adapter preprocessing must match the official sinc resampler'
    assert data['boundary']['completion_status'] == 'complete'
    assert data['boundary']['total_windows'] == 1
    assert data['boundary']['parameters']['resampled_frames'] == 80000
    result = data['result']
    assert result['time_origin'] == 'excerpt_seconds'
    assert result['parameters']['window_seconds'] == 5
    assert result['parameters']['input_channels'] == 2
    assert result['model']['revision'] is None
    assert any('phase cancellation' in warning for warning in result['warnings'])
    assert json.loads(Path(result['trace_path']).read_text())['notes'] == result['notes']
    assert source.read_bytes() == original


def test_analysis_validation_checks_notes_without_expectation_of_generated_audio(tmp_path):
    from speech_agent.models.registry import get_model, implementation
    spec = get_model('muscriptor')
    assert spec.validation is not None and spec.validation.requires_audio
    result = dict(notes=[dict(note_id='note-0', pitch=60, start_seconds=.1,
        end_seconds=.3, instrument='acoustic_piano', program=0, is_drum=False,
        end_estimated=False)], time_origin='excerpt_seconds', completion_status='complete', coverage_seconds=1)
    client = SimpleNamespace(music_transcribe=lambda *args: result)
    source = tmp_path/'source.wav'
    sf.write(source, np.zeros(8000), 8000)
    actual = implementation(spec.validation.run)(client, {}, source, tmp_path)
    assert actual['result'] == result and actual['note_checks']['note_count'] == 1
    result['completion_status'] = 'partial'
    with pytest.raises(ValueError, match='complete'):
        implementation(spec.validation.run)(client, {}, source, tmp_path)


def test_runtime_rejects_oversize_and_nonfinite_input_without_model_loading(tmp_path):
    module = runtime_module()
    instance = module.MuScriptorRuntime({'checkpoint': str(tmp_path/'missing'), 'device': 'cpu'})
    for data, match in [(np.zeros(30*100+1), '30'), (np.array([np.nan]), 'finite')]:
        path = tmp_path/'source.wav'
        sf.write(path, data, 100, subtype='FLOAT')
        with pytest.raises(ValueError, match=match):
            instance.transcribe(dict(source_path=str(path), output_dir=str(tmp_path), instruments=None))


def test_model_host_accepts_transcribe_and_rejects_text_generation_arguments():
    from speech_agent.models.host import ModelHost
    host = ModelHost('muscriptor', {'muscriptor': {}}, SimpleNamespace())
    request = dict(request_id='a'*32, settings=host.settings,
                   arguments=dict(op='transcribe', source_path='/excerpt.wav', output_dir='/out', instruments=None))
    assert host.submit(request)['status'] == 'queued'
    request = {**request, 'request_id': 'b'*32, 'arguments': {**request['arguments'], 'instruction': 'judge'}}
    with pytest.raises(ValueError, match='arguments'):
        host.submit(request)


def test_real_worker_reuses_load_and_cancellation_keeps_completed_trace_then_reloads(tmp_path):
    import os
    import threading
    import time
    from speech_agent.models.bootstrap import create_worker
    from speech_agent.models.clients import EngineError
    python, _ = muscriptor_test_paths()
    if python is None or not python.is_file():
        pytest.skip('MuScriptor environment needed for real Torch/torchaudio worker preprocessing')
    repository = tmp_path/'official-source-fixture'
    package = repository/'muscriptor'
    package.mkdir(parents=True)
    (package/'__init__.py').write_text('''from pathlib import Path
from types import SimpleNamespace as NS
import time
class TranscriptionModel:
    @classmethod
    def load_model(cls, checkpoint, **kwargs):
        root = Path(checkpoint).parent
        with (root/'loads').open('a') as stream: stream.write('loaded\\n')
        instance = cls()
        instance.root = root
        return instance
    def _program_for_instrument(self, name): return 0
    def transcribe(self, audio, **kwargs):
        if (self.root/'block').exists():
            (self.root/'entered').write_text('entered')
            time.sleep(30)
        note = NS(index=0, start_time=.1, pitch=60, instrument='acoustic_piano')
        yield NS(completed=0,total=1)
        yield note
        yield NS(start_event=note,end_time=.7)
        yield NS(completed=1,total=1)
''')
    checkpoint = tmp_path/'model.safetensors'
    checkpoint.write_bytes(b'fixture')
    source = tmp_path/'source.wav'
    sf.write(source, np.zeros(16000), 16000)
    config = dict(python=str(python), repo=str(repository), checkpoint=str(checkpoint), device='cpu', timeout=15)
    payload = dict(op='transcribe', source_path=str(source), output_dir=str(tmp_path/'out'), instruments=None, config=config)
    with create_worker({'muscriptor': config}, 'muscriptor', tmp_path/'worker.log') as worker:
        worker.request(dict(op='load', config=config))
        worker.request(dict(op='load', config=config))
        first = worker.request(payload)
        assert first['notes'][0]['end_seconds'] == .7
        trace = Path(first['trace_path'])
        original_trace = trace.read_bytes()
        assert (tmp_path/'loads').read_text().splitlines() == ['loaded']
        (tmp_path/'block').write_text('block')
        failures = []
        def blocked():
            try:
                worker.request(payload)
            except EngineError as exc:
                failures.append(str(exc))
        thread = threading.Thread(target=blocked)
        thread.start()
        deadline = time.monotonic()+5
        while not (tmp_path/'entered').exists() and time.monotonic()<deadline:
            time.sleep(.03)
        assert (tmp_path/'entered').exists(), 'Production inference did not start'
        worker.cancel()
        thread.join(2)
        assert not thread.is_alive() and len(failures) == 1
        assert trace.read_bytes() == original_trace
        assert list((tmp_path/'out').glob('transcription-*.json')) == [trace]
        (tmp_path/'block').unlink()
        next_result = worker.request(payload)
        assert next_result['completion_status'] == 'complete'
        assert next_result['trace_path'] != first['trace_path']
        assert (tmp_path/'loads').read_text().splitlines() == ['loaded', 'loaded']


def test_importing_registry_and_constructing_runtime_needs_only_standard_library():
    import subprocess
    import sys
    script = '''import sys
from speech_agent.models.registry import get_model, implementation
cls = implementation(get_model('muscriptor').runtime)
runtime = cls(dict(checkpoint='/missing',device='cuda:0'))
assert runtime.model is None
assert not {'torch','torchaudio','numpy','soundfile','muscriptor'}.intersection(sys.modules)
'''
    result = subprocess.run([sys.executable, '-S', '-c', script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(('device', 'expected_devices'), [('cuda:6', [6]), ('cuda', [0]), ('cpu', [])])
def test_preload_keeps_official_default_device_sync_on_the_configured_gpu(tmp_path, device, expected_devices):
    """Catch a cuda:N model leaking a context onto default cuda:0 via upstream sync.

    Run the real adapter and pinned accelerator helper. Only CUDA side effects and
    the large model load are replaced so this regression never allocates a GPU.
    """
    import os
    import subprocess
    python, repository = muscriptor_test_paths()
    accelerator = repository/'muscriptor/accelerator.py' if repository is not None else None
    if python is None or not python.is_file() or accelerator is None or not accelerator.is_file():
        pytest.skip('Optional MuScriptor interpreter/source absent; install it or set MUSCRIPTOR_TEST_PYTHON and MUSCRIPTOR_TEST_SOURCE')
    weights = tmp_path/'model.safetensors'
    weights.write_bytes(b'fixture')
    script = r'''import importlib.util, json, sys
from types import SimpleNamespace as NS
import torch
from speech_agent.models.muscriptor.runtime import MuScriptorRuntime
current, touched, loads = 0, set(), []
def set_device(value):
    global current
    selected = torch.device(value)
    assert selected.type == 'cuda' and selected.index is not None
    current = selected.index

def synchronize():
    touched.add(current)

torch.cuda.set_device = set_device
torch.accelerator.current_device_index = lambda: current
torch.accelerator.synchronize = synchronize
spec = importlib.util.spec_from_file_location('official_accelerator', sys.argv[2])
accelerator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accelerator)

def load_model(checkpoint, *, device, dtype):
    loads.append(device)
    if device.startswith('cuda'):
        selected = torch.device(device)
        touched.add(current if selected.index is None else selected.index)
        accelerator.synchronize()
    return NS(device=device)

sys.modules['muscriptor'] = NS(TranscriptionModel=NS(load_model=load_model))
runtime = MuScriptorRuntime(dict(checkpoint=sys.argv[1],device=sys.argv[3]))
assert runtime.model is None and not touched
runtime.preload()
runtime.preload()
if sys.argv[3].startswith('cuda'):
    accelerator.synchronize()
print(json.dumps(dict(touched=sorted(touched),loads=loads,device=runtime.model.device)))
'''
    child = subprocess.run([str(python), '-c', script, str(weights), str(accelerator), device],
                           capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
    result = json.loads(child.stdout)
    assert result['touched'] == expected_devices, 'Official synchronization must not touch an unconfigured GPU'
    assert result['loads'] == [device] and result['device'] == device
