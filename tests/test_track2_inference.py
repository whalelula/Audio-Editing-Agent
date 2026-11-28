"""Track2 batch contracts without cloud inference; Projects and WAV export are real."""
import copy
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.configuration.loader import load_config


@pytest.fixture(scope='module')
def runner():
    path = Path(__file__).parents[1] / 'scripts' / 'run_track2_inference.py'
    assert path.is_file(), 'Track2 runner has not been implemented'
    spec = importlib.util.spec_from_file_location('track2_runner_contract', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def config():
    loaded = load_config()
    return {'dsp': {'ffmpeg_path': loaded['dsp']['ffmpeg_path']},
            'render_limits': {'max_duration_seconds': 600, 'max_samples': 60000000}}


def wav(path, value=.125, *, sample_rate=24000, channels=2, seconds=.1):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.full((round(sample_rate * seconds), channels), value, np.float32),
             sample_rate, subtype='FLOAT')
    return path


def message(text, *urls):
    return {'role': 'user', 'content': [{'type': 'text', 'text': text}] +
            [{'type': 'audio', 'audio_url': url} for url in urls]}


def record(identifier='case-a', *, turns=None):
    return {'id': identifier, 'messages': turns or [message('Double the volume.', 'wav/input.wav')]}


def dataset_settings(root, rows, *, expected_count=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'track2_agent.json').write_text(json.dumps(rows), encoding='utf-8')
    return {'dataset_root': str(root), 'dataset_file': 'track2_agent.json',
            'expected_count': len(rows) if expected_count is None else expected_count}


class LocalSession:
    """Only native Agent execution is replaced; all playback edits use real Project."""
    def __init__(self, identifier, project, execute):
        self.id = identifier
        self.root_id = identifier
        self.project = project
        self.action = execute
        self.instructions = []

    def execute(self, instruction, on_event=None):
        self.instructions.append(instruction)
        if on_event is not None:
            on_event({'type': 'contract_event', 'sequence': len(self.instructions)})
        return self.action(self, instruction)


class LocalRuntime:
    def __init__(self, root, execute):
        self.root = root
        self.action = execute
        self.sessions = {}
        self.conversation = None

    def create(self, audio=None, reference_audio=None, render_limits=None):
        identifier = 'session-' + str(len(self.sessions) + 1)
        project = Project.create(self.root / identifier / 'project', audio,
                                 render_limits, reference_audio=reference_audio)
        self.sessions[identifier] = LocalSession(identifier, project, self.action)
        return identifier

    def activate(self, identifier):
        return self.sessions[identifier]


def completed(session):
    if not session.project.clips():
        session.project.add_clip(session.project.original_sample_id)
    render = session.project.export()
    session.project.state['current_output_path'] = render['path']
    session.project.save('contract_completed')
    return {'status': 'completed', 'committed': True, 'output_path': render['path'],
            'turn_id': 'turn-' + str(len(session.instructions)), 'render_id': render['render_id']}


def test_load_all_500_rows_without_filtering_or_rewriting(runner, tmp_path):
    wav(tmp_path / 'wav/input.wav')
    rows = [record('case-' + str(i)) for i in range(500)]
    rows[27]['messages'].append(message('Retain the first edit.', 'wav/input.wav'))
    original = copy.deepcopy(rows)
    settings = dataset_settings(tmp_path, rows, expected_count=500)
    actual = runner.load_samples(settings)
    assert actual == original
    assert len(actual) == 500
    assert [item['id'] for item in actual] == ['case-' + str(i) for i in range(500)]
    assert len(actual[27]['messages']) == 2
    assert json.loads((tmp_path / 'track2_agent.json').read_text()) == original


@pytest.mark.parametrize('problem', ['count', 'duplicate', 'traversal', 'remote', 'missing',
                                     'non-user', 'empty-text', 'unsupported-content'])
def test_load_rejects_invalid_external_dataset(runner, tmp_path, problem):
    wav(tmp_path / 'wav/input.wav')
    rows = [record()]
    expected = 1
    error = ValueError
    if problem == 'count':
        expected = 500
    elif problem == 'duplicate':
        rows.append(copy.deepcopy(rows[0]))
        expected = 2
    elif problem == 'traversal':
        outside = wav(tmp_path.parent / (tmp_path.name + '-outside.wav'))
        rows[0]['messages'][0]['content'][1]['audio_url'] = '../' + outside.name
    elif problem == 'remote':
        rows[0]['messages'][0]['content'][1]['audio_url'] = 'https://example.org/audio.wav'
        error = (ValueError, FileNotFoundError)
    elif problem == 'missing':
        rows[0]['messages'][0]['content'][1]['audio_url'] = 'wav/absent.wav'
        error = (ValueError, FileNotFoundError)
    elif problem == 'non-user':
        rows[0]['messages'][0]['role'] = 'assistant'
    elif problem == 'empty-text':
        rows[0]['messages'][0]['content'][0]['text'] = '   '
    elif problem == 'unsupported-content':
        rows[0]['messages'][0]['content'].append({'type': 'video', 'video_url': 'clip.mp4'})
    settings = dataset_settings(tmp_path, rows, expected_count=expected)
    with pytest.raises(error):
        runner.load_samples(settings)


def test_three_audio_refs_are_imported_once_and_explicitly_mapped_in_order(runner, tmp_path, config):
    root = tmp_path / 'data'
    for index, value in enumerate((.125, .25, .375), 1):
        wav(root / f'wav/audio{index}.wav', value)
    sample = record(turns=[message('Use audio one, two, and three in that order.',
                                  'wav/audio1.wav', 'wav/audio2.wav', 'wav/audio3.wav')])
    runtime = LocalRuntime(tmp_path / 'sessions', lambda session, instruction: completed(session))
    result = runner.run_item(runtime, sample, root, tmp_path / 'results', config)
    assert result['status'] == 'completed'
    assert len(runtime.sessions) == 1
    session = next(iter(runtime.sessions.values()))
    assert len(session.project.state['assets']) == 3
    assert len(session.project.clips()) == 1
    instruction = session.instructions[0]
    assert sample['messages'][0]['content'][0]['text'] in instruction
    positions = [instruction.index(f'wav/audio{index}.wav') for index in (1, 2, 3)]
    assert positions[0] < positions[1] < positions[2]
    ordered_asset_ids = []
    for value in (.125, .25, .375):
        ordered_asset_ids.append(next(identifier for identifier in session.project.state['assets']
                                      if float(session.project.sample(identifier).data.mean()) == value))
    asset_positions = [instruction.index(identifier) for identifier in ordered_asset_ids]
    assert asset_positions[0] < asset_positions[1] < asset_positions[2]
    assert session.project.original_sample_id == ordered_asset_ids[0]
    assert session.project.state['reference_sample_id'] == ordered_asset_ids[1]
    assert result['session_id'] == session.id
    assert result['root_id'] == session.root_id
    assert result['elapsed_seconds'] >= 0
    trace = tmp_path / 'results/traces/case-a.json'
    assert json.loads(trace.read_text())['status'] == 'completed'
    events = tmp_path / 'results/traces/case-a.events.jsonl'
    assert any(json.loads(line)['event'].get('type') == 'contract_event' for line in events.read_text().splitlines())


def test_dual_turn_reuses_project_and_repeated_input_keeps_first_edit(runner, tmp_path, config):
    root = tmp_path / 'data'
    source = wav(root / 'wav/input.wav')
    original_bytes = source.read_bytes()
    observations = []
    def edit(session, instruction):
        if len(session.instructions) == 1:
            session.project.add_clip(session.project.original_sample_id)
        clip = session.project.clips()[0]
        observations.append(clip.gain)
        session.project.update_clip(clip.clip_id, gain=2 if len(session.instructions) == 1 else 3)
        return completed(session)
    sample = record(turns=[message('Double the volume.', 'wav/input.wav'),
                           message('Now increase the edited result by another half.', 'wav/input.wav')])
    runtime = LocalRuntime(tmp_path / 'sessions', edit)
    results_root = tmp_path / 'results'
    result = runner.run_item(runtime, sample, root, results_root, config)
    assert result['status'] == 'completed'
    assert observations == [1, 2]
    assert len(runtime.sessions) == 1
    session = next(iter(runtime.sessions.values()))
    assert len(session.instructions) == 2
    assert len(session.project.state['assets']) == 1
    assert session.project.clips()[0].gain == 3
    assert source.read_bytes() == original_bytes
    output = Path(result['audio_path'])
    if not output.is_absolute():
        output = results_root / output
    samples, sample_rate = sf.read(output)
    assert sample_rate == 16000
    assert np.mean(samples[20:-20]) == pytest.approx(.375, abs=1e-4)
    assert len(result['turns']) == 2


@pytest.mark.parametrize('status', ['incomplete', 'uncertain', 'agent_error', 'cancelled'])
def test_failed_first_turn_never_exports_fallback_or_executes_next_turn(runner, tmp_path, config, status):
    root = tmp_path / 'data'
    wav(root / 'wav/input.wav')
    def fail(session, instruction):
        report = completed(session)
        report.update(status=status, committed=False)
        return report
    runtime = LocalRuntime(tmp_path / 'sessions', fail)
    sample = record(turns=[message('First edit.', 'wav/input.wav'), message('Second edit.', 'wav/input.wav')])
    result = runner.run_item(runtime, sample, root, tmp_path / 'results', config)
    assert result['status'] == status
    assert not result.get('audio_path')
    assert len(next(iter(runtime.sessions.values())).instructions) == 1
    assert not list((tmp_path / 'results/audio').glob('*.wav'))
    assert json.loads((tmp_path / 'results/traces/case-a.json').read_text())['status'] == status


def test_uncommitted_completion_cannot_be_reported_as_success(runner, tmp_path, config):
    root = tmp_path / 'data'
    wav(root / 'wav/input.wav')
    def uncommitted(session, instruction):
        report = completed(session)
        report['committed'] = False
        return report
    result = runner.run_item(LocalRuntime(tmp_path / 'sessions', uncommitted), record(), root,
                             tmp_path / 'results', config)
    assert result['status'] != 'completed'
    assert not result.get('audio_path')


def test_execute_exception_is_preserved_as_agent_error(runner, tmp_path, config):
    root = tmp_path / 'data'
    wav(root / 'wav/input.wav')
    def broken(session, instruction):
        raise RuntimeError('native execution unavailable')
    result = runner.run_item(LocalRuntime(tmp_path / 'sessions', broken), record(), root,
                             tmp_path / 'results', config)
    assert result['status'] == 'agent_error'
    assert not result.get('audio_path')
    assert 'native execution unavailable' in (tmp_path / 'results/traces/case-a.json').read_text()


def test_export_error_has_distinct_failure_status(runner, tmp_path, config, monkeypatch):
    root = tmp_path / 'data'
    wav(root / 'wav/input.wav')
    def broken_export(source, destination, ffmpeg_path):
        raise ValueError('final WAV is outside challenge limits')
    monkeypatch.setattr(runner, 'export_audio', broken_export)
    runtime = LocalRuntime(tmp_path / 'sessions', lambda session, instruction: completed(session))
    result = runner.run_item(runtime, record(), root, tmp_path / 'results', config)
    assert result['status'] == 'export_failed'
    assert not result.get('audio_path')


def test_export_resamples_downmixes_and_writes_pcm16(runner, tmp_path, config):
    source = wav(tmp_path / 'source.wav', channels=2, sample_rate=24000, seconds=.2)
    destination = tmp_path / 'output.wav'
    runner.export_audio(source, destination, config['dsp']['ffmpeg_path'])
    info = sf.info(destination)
    assert (info.samplerate, info.channels, info.subtype, info.format) == (16000, 1, 'PCM_16', 'WAV')
    assert info.duration == pytest.approx(.2)
    assert np.mean(sf.read(destination)[0][20:-20]) == pytest.approx(.125, abs=1e-4)


def test_export_rejects_audio_longer_than_300_seconds(runner, tmp_path, config):
    source = wav(tmp_path / 'long.wav', sample_rate=8000, channels=1, seconds=300.01)
    with pytest.raises(ValueError):
        runner.export_audio(source, tmp_path / 'output.wav', config['dsp']['ffmpeg_path'])


def test_batch_overlaps_at_configured_bound_preserves_order_and_prints_each_result(runner, tmp_path, config, monkeypatch, capsys):
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=3)
    active = 0
    peak = 0
    def item(runtime, sample, dataset_root, results_root, config):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait()
            time.sleep(.015 if int(sample['id'][-1]) % 2 else .04)
            return {'id': sample['id'], 'status': 'incomplete' if sample['id'] == 'case-2' else 'completed',
                    'elapsed_seconds': .04, 'turns': [], 'session_id': sample['id'], 'root_id': sample['id']}
        finally:
            with lock:
                active -= 1
    monkeypatch.setattr(runner, 'run_item', item)
    samples = [record('case-' + str(i)) for i in range(6)]
    settings = {'parallelism': 2, 'dataset_root': str(tmp_path)}
    (tmp_path / 'results').mkdir()
    results = runner.run_batch(object(), samples, settings, tmp_path / 'results', config)
    assert peak == 2
    assert active == 0
    assert [result['id'] for result in results] == [sample['id'] for sample in samples]
    assert [result['status'] for result in results].count('incomplete') == 1
    lines = [line for line in capsys.readouterr().out.splitlines() if re.search(r'\[[1-6]/6\]', line)]
    assert len(lines) == 6
    assert [int(re.search(r'\[(\d+)/6\]', line).group(1)) for line in lines] == [1, 2, 3, 4, 5, 6]
    for sample in samples:
        line = next(line for line in lines if sample['id'] in line)
        assert ('incomplete' if sample['id'] == 'case-2' else 'completed') in line
        assert re.search(r'\d+(?:\.\d+)?\s*s', line)


def final_result(root, identifier, *, status='completed', valid_audio=True):
    relative = 'audio/' + identifier + '.wav'
    if status == 'completed' and valid_audio:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.full(1600, .125), 16000, subtype='PCM_16')
    result = {'id': identifier, 'status': status, 'elapsed_seconds': .1, 'turns': [],
              'session_id': 'session-' + identifier, 'root_id': 'session-' + identifier}
    if status == 'completed':
        result['audio_path'] = relative
    return result


def test_finalization_requires_every_terminal_case_before_copy(runner, tmp_path):
    root = tmp_path / 'results'
    root.mkdir()
    samples = [record('case-a'), record('case-b')]
    partial = [final_result(root, 'case-a')]
    archive = tmp_path / 'archive'
    with pytest.raises(ValueError):
        runner.finalize_batch(samples, partial, root, archive)
    assert not archive.exists()
    with pytest.raises(ValueError):
        runner.finalize_batch(samples, partial + [final_result(root, 'case-b', status='running')], root, archive)
    assert not archive.exists()


def test_finalization_copies_entire_runtime_tree_with_exact_manifest(runner, tmp_path):
    root = tmp_path / 'results'
    (root / 'traces/nested').mkdir(parents=True)
    (root / 'traces/nested/retained.json').write_text('{"evidence": true}')
    samples = [record('case-a'), record('case-b')]
    results = [final_result(root, 'case-a'), final_result(root, 'case-b')]
    archive = tmp_path / 'archive'
    summary = runner.finalize_batch(samples, results, root, archive)
    assert summary['submission_valid'] is True
    assert Path(summary['archive_path']) == archive
    expected = [{'id': 'case-a', 'audio_path': 'audio/case-a.wav'},
                {'id': 'case-b', 'audio_path': 'audio/case-b.wav'}]
    assert [json.loads(line) for line in (archive / 'submission.jsonl').read_text().splitlines()] == expected
    assert (archive / 'traces/nested/retained.json').read_bytes() == (root / 'traces/nested/retained.json').read_bytes()
    for identifier in ('case-a', 'case-b'):
        assert (archive / 'audio' / (identifier + '.wav')).read_bytes() == (root / 'audio' / (identifier + '.wav')).read_bytes()
    metadata = json.loads((archive / 'run_meta.json').read_text())
    assert metadata['submission_valid'] is True
    assert metadata['counts']['completed'] == 2


def test_terminal_failures_are_archived_without_placeholder_success(runner, tmp_path):
    root = tmp_path / 'results'
    root.mkdir()
    samples = [record('case-a'), record('case-b')]
    results = [final_result(root, 'case-a'), final_result(root, 'case-b', status='incomplete')]
    archive = tmp_path / 'archive'
    summary = runner.finalize_batch(samples, results, root, archive)
    assert summary['submission_valid'] is False
    assert archive.is_dir()
    manifest = [json.loads(line) for line in (archive / 'submission.jsonl').read_text().splitlines()]
    assert manifest == [{'id': 'case-a', 'audio_path': 'audio/case-a.wav'}]
    assert not (archive / 'audio/case-b.wav').exists()
    metadata = json.loads((archive / 'run_meta.json').read_text())
    assert metadata['counts']['incomplete'] == 1
    assert metadata['submission_valid'] is False
    assert 'case-b' in json.dumps(metadata)


@pytest.mark.parametrize('corruption', ['missing', 'wrong-format'])
def test_completed_label_does_not_make_missing_or_invalid_audio_valid(runner, tmp_path, corruption):
    root = tmp_path / 'results'
    root.mkdir()
    result = final_result(root, 'case-a', valid_audio=False)
    if corruption == 'wrong-format':
        wav(root / 'audio/case-a.wav', sample_rate=24000, channels=2)
    with pytest.raises(ValueError):
        runner.finalize_batch([record('case-a')], [result], root, tmp_path / 'archive')
    assert not (tmp_path / 'archive').exists()


def test_duplicate_results_cannot_hide_a_missing_case(runner, tmp_path):
    root = tmp_path / 'results'
    root.mkdir()
    first = final_result(root, 'case-a')
    with pytest.raises(ValueError):
        runner.finalize_batch([record('case-a'), record('case-b')], [first, copy.deepcopy(first)], root,
                              tmp_path / 'archive')
    assert not (tmp_path / 'archive').exists()


def test_archive_never_overwrites_existing_run(runner, tmp_path):
    root = tmp_path / 'results'
    root.mkdir()
    result = final_result(root, 'case-a')
    archive = tmp_path / 'archive'
    archive.mkdir()
    (archive / 'previous-result.txt').write_text('preserved')
    with pytest.raises(FileExistsError):
        runner.finalize_batch([record('case-a')], [result], root, archive)
    assert (archive / 'previous-result.txt').read_text() == 'preserved'
    assert not (archive / 'audio').exists()


def test_git_identity_uses_real_branch_worktree_and_dirty_state(runner, tmp_path):
    repository = tmp_path / 'checkout'
    repository.mkdir()
    subprocess.run(['git', 'init', '-q', '-b', 'codex/track2-contract', str(repository)], check=True)
    subprocess.run(['git', '-C', str(repository), '-c', 'user.name=Track2 Test',
                    '-c', 'user.email=track2@example.invalid', 'commit', '-q', '--allow-empty', '-m', 'fixture'], check=True)
    head = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip()
    clean = runner.git_identity(repository)
    assert clean['branch'] == 'codex/track2-contract'
    assert Path(clean['worktree']).resolve() == repository.resolve()
    assert clean['head'] == head
    assert clean['dirty'] is False
    (repository / 'new-input.txt').write_text('dirty')
    assert runner.git_identity(repository)['dirty'] is True


@pytest.mark.parametrize('problem', ['no-output', 'stale-output', 'outside-project'])
def test_only_current_adopted_project_export_can_be_submitted(runner, tmp_path, config, problem):
    root = tmp_path / 'data'
    wav(root / 'wav/input.wav')
    def invalid_export(session, instruction):
        report = completed(session)
        if problem == 'no-output':
            report['output_path'] = None
        elif problem == 'stale-output':
            report['output_path'] = session.project.export()['path']
        else:
            report['output_path'] = str(root / 'wav/input.wav')
        return report
    runtime = LocalRuntime(tmp_path / 'sessions', invalid_export)
    result = runner.run_item(runtime, record(), root, tmp_path / 'results', config)
    assert result['status'] == 'export_failed'
    assert not result.get('audio_path')
    assert not list((tmp_path / 'results/audio').glob('*.wav'))


def test_export_rejects_zero_duration(runner, tmp_path, config):
    source = wav(tmp_path / 'empty.wav', seconds=0)
    with pytest.raises(ValueError):
        runner.export_audio(source, tmp_path / 'output.wav', config['dsp']['ffmpeg_path'])
