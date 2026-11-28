"""Single-sample launch contract; Agent/remote inference is a subprocess test double."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def launcher():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'run_mmae_one.py'
    assert path.is_file(), 'The single-sample launcher has not been implemented'
    spec = importlib.util.spec_from_file_location('mmae_one', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


@pytest.fixture
def case(tmp_path):
    root = tmp_path / 'data'
    audio = root / 'wav' / 'selected' / 'audio1.wav'
    audio.parent.mkdir(parents=True)
    sf.write(audio, np.full((373728, 2), 0.125, dtype=np.float32), 48000)
    sample = {
        'id': 'selected', 'complexity': 'single', 'modality': 'speech',
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': '  Make this cheerful; $(do-not-execute) "保留"\n'},
            {'type': 'audio', 'audio_url': 'wav/selected/audio1.wav'},
        ]}],
        'rubrics': [{'question': 'This must not enter the editing instruction'}],
    }
    other = deepcopy(sample)
    other['id'] = 'not-selected'
    other['messages'][0]['content'][1]['audio_url'] = 'missing.wav'
    metadata = root / 'MMAE-meta.json'
    write_json(metadata, [other, sample])
    config = {
        'sample_id': 'selected', 'metadata': str(metadata), 'audio_root': str(root),
        'deployment_manifest': str(tmp_path / 'cloud' / 'deployment-manifest.json'),
        'output_root': str(tmp_path / 'validation'), 'expected_cloud_engine': 'auk',
    }
    config_path = tmp_path / 'task.json'
    write_json(config_path, config)
    return dict(config=config, config_path=config_path, metadata=metadata,
                audio=audio, sample=sample, tmp=tmp_path)


def test_selects_by_id_and_keeps_full_source_and_original_instruction(launcher, case):
    before = (case['audio'].read_bytes(), case['metadata'].read_bytes())
    selected = launcher.select_sample(case['config'])
    assert selected['record'] == case['sample']
    assert selected['instruction'] == '  Make this cheerful; $(do-not-execute) "保留"\n'
    assert selected['audio_path'] == str(case['audio'])
    assert selected['audio']['frames'] == 373728
    assert selected['audio']['duration_seconds'] == 7.786
    assert selected['audio']['sample_rate'] == 48000
    assert selected['audio']['channels'] == 2
    assert (case['audio'].read_bytes(), case['metadata'].read_bytes()) == before


def test_cli_prepares_without_starting_cloud_services(case):
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'run_mmae_one.py'
    result = subprocess.run([sys.executable, str(script), '--config', str(case['config_path']),
                             '--prepare-only'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['status'] == 'prepared'
    assert report['agent']['exit_code'] is None


@pytest.mark.parametrize('duplicate', [False, True])
def test_unknown_and_duplicate_id_are_errors(launcher, case, duplicate):
    write_json(case['metadata'], [case['sample'], case['sample']] if duplicate else [])
    with pytest.raises(ValueError, match='exactly one'):
        launcher.select_sample(case['config'])


@pytest.mark.parametrize('change', ['turn', 'audio', 'text', 'role', 'image', 'empty'])
def test_unsupported_scope_is_rejected_instead_of_taking_first_item(launcher, case, change):
    sample = case['sample']
    message = sample['messages'][0]
    if change == 'turn':
        sample['messages'].append(deepcopy(message))
    elif change in ('audio', 'text'):
        message['content'].append(deepcopy(message['content'][1 if change == 'audio' else 0]))
    elif change == 'role':
        message['role'] = 'assistant'
    elif change == 'image':
        message['content'].append({'type': 'image', 'url': 'image.png'})
    else:
        message['content'][0]['text'] = '  '
    write_json(case['metadata'], [sample])
    with pytest.raises(ValueError):
        launcher.select_sample(case['config'])


def test_audio_root_has_no_cwd_or_metadata_directory_fallback(launcher, case, monkeypatch):
    wrong = case['tmp'] / 'wrong-root'
    wrong.mkdir()
    case['config']['audio_root'] = str(wrong)
    monkeypatch.chdir(case['audio'].parents[2])
    with pytest.raises(FileNotFoundError):
        launcher.select_sample(case['config'])


def test_audio_cannot_escape_explicit_root(launcher, case):
    case['sample']['messages'][0]['content'][1]['audio_url'] = '../outside.wav'
    write_json(case['metadata'], [case['sample']])
    with pytest.raises(ValueError, match='audio_root'):
        launcher.select_sample(case['config'])


def test_prepare_without_deployment_records_real_input_only(launcher, case, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Preparation must not start the Agent or a cloud request')
    monkeypatch.setattr(launcher.subprocess, 'run', forbidden)
    result = launcher.prepare_run(case['config_path'])
    assert result['status'] == 'prepared'
    assert result['agent']['exit_code'] is None
    assert result['cloud_execution']['status'] == 'unverified'
    assert result['input_audio']['duration_seconds'] == 7.786
    run = Path(result['run_directory'])
    assert json.loads((run / 'sample.json').read_text()) == case['sample']
    assert json.loads((run / 'mmae-validation-report.json').read_text()) == result
    assert not (run / 'predictions.json').exists()
    assert not (run / 'project').exists()


def test_existing_run_directory_is_never_overwritten_even_when_empty(launcher, case):
    output = Path(case['config']['output_root']) / 'existing'
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        launcher.prepare_run(case['config_path'], output_dir=output)
    assert list(output.iterdir()) == []
    marker = output / 'marker'
    marker.write_text('keep')
    with pytest.raises(FileExistsError):
        launcher.prepare_run(case['config_path'], output_dir=output)
    assert marker.read_text() == 'keep'


def test_bad_sample_still_has_failure_report(launcher, case):
    write_json(case['metadata'], [])
    result = launcher.prepare_run(case['config_path'])
    assert result['status'] == 'failed'
    assert result['failures']
    assert Path(result['report_path']).is_file()


@pytest.mark.parametrize('bad_input', ['malformed_message', 'undecodable_audio'])
def test_unreadable_input_is_saved_as_failure(launcher, case, bad_input):
    if bad_input == 'malformed_message':
        case['sample']['messages'] = [None]
        write_json(case['metadata'], [case['sample']])
    else:
        case['audio'].write_bytes(b'not an audio file')
    result = launcher.prepare_run(case['config_path'])
    assert result['status'] == 'failed'
    assert result['failures']
    assert Path(result['report_path']).is_file()


@pytest.mark.parametrize('manifest', [None, [], {'status': 'prepared'}, {'status': 'submitted'},
                                     {'status': 'services_verified', 'client_config_path': 'relative.json'}])
def test_public_cli_blocks_unready_or_invalid_deployment(launcher, case, monkeypatch, capsys, manifest):
    if manifest is not None:
        write_json(Path(case['config']['deployment_manifest']), manifest)
    def forbidden(*args, **kwargs):
        pytest.fail('An unverified deployment must never start the Agent')
    monkeypatch.setattr(launcher.subprocess, 'run', forbidden)
    assert launcher.main(['--config', str(case['config_path'])]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'blocked'
    assert report['agent']['exit_code'] is None
    assert report['failures']


def verified_manifest(case):
    names = ['sam', 'auk', 'stable_audio', 'ace_step', 'qwen', 'deepseek']
    client = case['tmp'] / 'cloud' / 'client-config.json'
    connection = case['tmp'] / 'connections.json'
    write_json(connection, {'protocol_version': 'audio-artifacts/1', 'deployment_id': 'fixture-deployment',
        'services': {'auk': {'url': 'http://127.0.0.1:19000', 'instance_id': 'fixture-auk',
            'token_file': str(case['tmp'] / 'credential-reference'),
            'contract': {'protocol_version': 'audio-artifacts/1', 'engine': 'auk',
                'deployment_id': 'fixture-deployment', 'code_snapshot_id': 'fixture-snapshot',
                'inference': {}, 'provenance': {}}}}})
    write_json(client, {'model_services': {'mode': 'remote', 'connection_file': str(connection)}, 'qwen': {'provider': 'remote',
        'remote': {'base_url': 'http://127.0.0.1:19000/v1'}},
        'dsh': {'base_url': 'http://127.0.0.1:19000/anthropic'}})
    evidence = str(case['tmp'] / 'fixture-evidence.json')
    write_json(Path(evidence), {'kind': 'real', 'passed': True, 'deployment_id': 'fixture-deployment'})
    return {
        'schema_version': 1, 'protocol_version': 'audio-artifacts/1',
        'deployment_id': 'fixture-deployment', 'status': 'services_verified',
        'checked_at': '2026-11-10T03:00:00Z', 'client_config_path': str(client),
        'connection_file': str(case['tmp'] / 'connections.json'),
        'image': {'manifest_path': str(case['tmp'] / 'image-manifest.json'),
                  'reference': 'fixture/image:v1', 'digest': 'sha256:' + '1' * 64},
        'code': {'snapshot_id': 'fixture-snapshot', 'snapshot_path': str(case['tmp'] / 'snapshot')},
        'job': {'id': 'fixture-job', 'portal_url': 'https://example.test/fixture-job',
                'vc': 'fixture-vc', 'workspace': 'fixture-workspace', 'region': 'eastus',
                'allocated_gpus': 8, 'sla_tier': 'premium'},
        'services': {name: {'ready': True, 'instance_id': 'fixture-' + name,
                           'node_index': 0, 'gpus': [], 'client_url': 'http://127.0.0.1:19000',
                           'cloud_url': 'http://127.0.0.1:19000', 'identity': {'fixture': True},
                           'report_path': evidence} for name in names},
        'ssh': {'config_path': str(case['tmp'] / 'ssh.json'),
                'nodes': [{'node_index': 0, 'verified': True, 'host_alias': 'fixture-node',
                           'report_path': evidence}],
                'commands': {'connect': ['fixture', 'connect'], 'status': ['fixture', 'status'],
                             'disconnect': ['fixture', 'disconnect']}},
        'verification': {'passed': True, 'unverified': [], 'checks': {
            name: {'passed': True, 'kind': 'real', 'report_path': evidence, 'request_ids': ['fixture-rid']}
            for name in names + ['ssh', 'artifacts', 'parallel', 'cancellation']}},
    }


@pytest.mark.parametrize('problem', ['schema_version', 'protocol_version', 'simulated',
                                    'verification_failed', 'unverified', 'instance_id', 'missing_service',
                                    'ssh_coverage', 'simulated_evidence', 'wrong_evidence_deployment'])
def test_verified_label_cannot_bypass_stage2_contract(launcher, case, monkeypatch, capsys, problem):
    manifest = verified_manifest(case)
    if problem == 'schema_version':
        manifest['schema_version'] = 2
    elif problem == 'protocol_version':
        manifest['protocol_version'] = 'audio-artifacts/2'
    elif problem == 'simulated':
        manifest['verification']['checks']['auk']['kind'] = 'simulated'
    elif problem == 'verification_failed':
        manifest['verification']['passed'] = False
    elif problem == 'unverified':
        manifest['verification']['unverified'] = ['parallel']
    elif problem == 'instance_id':
        manifest['services']['auk']['instance_id'] = None
    elif problem == 'missing_service':
        del manifest['services']['qwen']
    elif problem == 'ssh_coverage':
        manifest['services']['auk']['node_index'] = 1
    else:
        path = Path(manifest['verification']['checks']['auk']['report_path'])
        evidence = json.loads(path.read_text())
        if problem == 'simulated_evidence':
            evidence['kind'] = 'simulated'
        else:
            evidence['deployment_id'] = 'unrelated-deployment'
        write_json(path, evidence)
    write_json(Path(case['config']['deployment_manifest']), manifest)
    def forbidden(*args, **kwargs):
        pytest.fail('Invalid deployment contract reached the Agent')
    monkeypatch.setattr(launcher, 'run_with_client', forbidden)
    assert launcher.main(['--config', str(case['config_path'])]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['status'] == 'blocked'


def test_verified_manifest_uses_only_declared_client_config(launcher, case, monkeypatch, capsys):
    manifest = verified_manifest(case)
    write_json(Path(case['config']['deployment_manifest']), manifest)
    used = []
    def run(report, client):
        used.append(str(client))
        report['status'] = 'agent_completed'
        return report
    monkeypatch.setattr(launcher, 'run_with_client', run)
    assert launcher.main(['--config', str(case['config_path'])]) == 0
    report = json.loads(capsys.readouterr().out)
    assert used == [str(case['tmp'] / 'cloud/client-config.json')]
    assert report['deployment']['deployment_id'] == 'fixture-deployment'
    assert report['deployment']['job_id'] == 'fixture-job'
    assert report['deployment']['status'] == 'services_verified'


@pytest.mark.parametrize('problem', ['local_model', 'qwen_cloud', 'direct_deepseek', 'old_qwen_port',
                                    'old_connection_path', 'old_model_instance'])
def test_verified_manifest_cannot_start_local_or_unrelated_backends(launcher, case, monkeypatch, capsys, problem):
    manifest = verified_manifest(case)
    client = Path(manifest['client_config_path'])
    settings = json.loads(client.read_text())
    if problem == 'local_model':
        settings['model_services']['mode'] = 'local'
    elif problem == 'qwen_cloud':
        settings['qwen']['provider'] = 'cloud'
    elif problem == 'direct_deepseek':
        settings['dsh']['base_url'] = 'https://api.deepseek.com/anthropic'
    elif problem == 'old_qwen_port':
        settings['qwen']['remote']['base_url'] = 'http://127.0.0.1:8001/v1'
    elif problem == 'old_connection_path':
        settings['model_services']['connection_file'] = str(case['tmp'] / 'old-connections.json')
    else:
        path = Path(settings['model_services']['connection_file'])
        connection = json.loads(path.read_text())
        connection['services']['auk']['instance_id'] = 'old-auk-instance'
        write_json(path, connection)
    write_json(client, settings)
    write_json(Path(case['config']['deployment_manifest']), manifest)
    def forbidden(*args, **kwargs):
        pytest.fail('Local or unrelated backends reached the Agent')
    monkeypatch.setattr(launcher, 'run_with_client', forbidden)
    assert launcher.main(['--config', str(case['config_path'])]) == 2
    assert json.loads(capsys.readouterr().out)['status'] == 'blocked'


def remote_receipt(project, deployment, *, missing_artifact=False, wrong_instance=False,
                   wrong_artifact_size=False, invalid_trace_json=False):
    """Stage-2 artifact_client's on-disk contract, without network or inference."""
    request_id = 'a' * 32
    root = project / 'work' / 'auk_fixture' / ('remote-' + request_id)
    artifact = root / 'artifacts' / 'edited.wav'
    artifact.parent.mkdir(parents=True)
    candidate = project / 'work/candidate.wav'
    artifact.write_bytes(candidate.read_bytes())
    contract = {'protocol_version': 'audio-artifacts/1', 'engine': 'auk',
                'deployment_id': 'fixture-deployment', 'code_snapshot_id': 'fixture-snapshot',
                'inference': {}, 'provenance': {}}
    instance = 'unrelated-instance' if wrong_instance else 'fixture-auk'
    receipt = {'protocol_version': 'audio-artifacts/1', 'engine': 'auk', 'request_id': request_id,
               'instance_id': instance, 'contract': contract, 'inputs': {},
               'arguments': {'transcript': 'The complete source speech.'}, 'state': 'submitted_or_unknown'}
    service = {'protocol_version': 'audio-artifacts/1', 'engine': 'auk',
               'request_id': request_id, 'instance_id': instance, 'load_count': 1,
               'deployment_id': 'fixture-deployment', 'code_snapshot_id': 'fixture-snapshot'}
    entry = {'file_id': 'b' * 32, 'relative_path': 'edited.wav', 'remote_path': '/cloud/output/edited.wav',
             'size': artifact.stat().st_size,
             'local_path': str(root / 'artifacts/missing.wav') if missing_artifact else str(artifact)}
    result = {'edited_path': str(artifact), 'metadata': {'service': service,
              'pe': {'instruction': 'Fixture enhanced prompt'},
              'transfer': {'protocol_version': 'audio-artifacts/1', 'request_id': request_id,
                           'receipt_path': str(root / 'request.json'), 'artifacts': [entry],
                           'transport': 'ssh-forwarded-http', 'complete': True}}}
    if wrong_artifact_size:
        entry['size'] += 1000
    if invalid_trace_json:
        trace = artifact.parent / 'trace.json'
        trace.write_text('invalid JSON')
        result['metadata']['transfer']['artifacts'].append({
            'file_id': 'c' * 32, 'relative_path': 'trace.json', 'remote_path': '/cloud/output/trace.json',
            'size': trace.stat().st_size, 'local_path': str(trace)})
    write_json(root / 'request.json', receipt)
    write_json(root / 'artifacts/.transfer-result.json', result)
    write_json(root / 'complete.json', {'request_id': request_id, 'complete': True})
    return root


@pytest.mark.parametrize('problem', ['none', 'missing_artifact', 'wrong_instance',
                                    'wrong_artifact_size', 'invalid_trace_json'])
def test_remote_receipts_are_correlated_and_missing_downloads_fail(launcher, case, monkeypatch, problem):
    prepared = launcher.prepare_run(case['config_path'])
    manifest = verified_manifest(case)
    prepared['deployment'].update(deployment_id='fixture-deployment', protocol_version='audio-artifacts/1',
                                  services=manifest['services'], code=manifest['code'])
    def run(argv, **kwargs):
        done = agent_result(argv, **kwargs)
        remote_receipt(Path(argv[9]), prepared['deployment'],
                       missing_artifact=problem == 'missing_artifact', wrong_instance=problem == 'wrong_instance',
                       wrong_artifact_size=problem == 'wrong_artifact_size', invalid_trace_json=problem == 'invalid_trace_json')
        return done
    monkeypatch.setattr(launcher.subprocess, 'run', run)
    report = launcher.run_with_client(prepared, case['config_path'])
    if problem == 'none':
        assert report['status'] == 'agent_completed'
        assert report['cloud_execution']['status'] == 'recorded'
        assert report['cloud_execution']['request_evidence'][0]['request_id'] == 'a' * 32
        assert report['prompt_enhancement']['status'] == 'recorded'
        assert report['validation_status'] == 'pending'
    else:
        assert report['status'] == 'failed'
        assert report['cloud_execution']['status'] == 'unverified'


def agent_result(argv, *, cwd, stdout, stderr, check, shell=False,
                 exit_code=0, status='completed', tool='AuK-edit-tool', review_status='pass'):
    """Replace external inference only, use the actual local Project implementation."""
    from speech_agent.audio import Project
    from speech_agent.execution.context import TurnContext
    from speech_agent.execution.operations import OperationLog

    assert not check and not shell
    assert argv[:2] == ['./run', '--config']
    assert argv[3:5] == ['run', '--audio']
    assert argv[6] == '--instruction' and argv[8] == '--output-dir'
    directory = Path(argv[9])
    project = Project.create(directory, argv[5])
    model_audio = directory / 'work' / 'candidate.wav'
    sf.write(model_audio, np.full(186864, 0.25, dtype=np.float32), 24000, subtype='FLOAT')
    candidate = project.import_asset(model_audio)
    project.state['playlist']['clips'].clear()
    project.add_clip(candidate.sample_id)
    rendered = project.export()
    # A final engine return is distinct from cloud provenance: this is a local fixture.
    OperationLog(directory).record(tool, 'edit', {'sample': candidate.sample_id},
        input_sample_id=project.original_sample_id, parameters={'instruction': argv[7]},
        turn_id='turn_fixture')
    context = TurnContext.create(directory, argv[7], turn_id='turn_fixture')
    context.record_render(rendered)
    context.cache_transcript(project.original_sample_id, {
        'sample_id': project.original_sample_id, 'transcript': 'The complete source speech.',
        'coverage_seconds': 7.786, 'provider': 'remote', 'model': 'Qwen3Omni-Instruct',
        'observed': {'source_duration_seconds': 7.786, 'start_seconds': 0, 'end_seconds': 7.786},
    })
    review = {'status': review_status, 'criteria': 'Cheerful emotion; preserve the words',
              'evidence': ['Fixture observation'], 'render_id': rendered['render_id'],
              'turn_id': 'turn_fixture', 'reference_sample_id': project.original_sample_id}
    write_json(directory / 'report.json', {
        'status': status, 'instruction': argv[7], 'output_path': rendered['path'],
        'project_path': str(directory / 'project.json'), 'render_id': rendered['render_id'],
        'review': review,
    })
    write_json(directory / 'runtime-config.json', {'fixture': True})
    write_json(directory / 'environment.json', {'fixture': True})
    (directory / 'logs' / 'dsh-events.jsonl').write_text('{"fixture": true}\n')
    stdout.write('fixture stdout\n')
    stderr.write('fixture stderr\n')
    return subprocess.CompletedProcess(argv, exit_code)


@pytest.mark.parametrize('problem', ['output_format', 'asset_metadata', 'output_limits', 'wrong_output_format', 'missing_render'])
def test_unrenderable_or_incomplete_project_is_not_completed(launcher, case, monkeypatch, problem):
    prepared = launcher.prepare_run(case['config_path'])
    def run(argv, **kwargs):
        done = agent_result(argv, **kwargs)
        project = Path(argv[9])
        path = project / 'project.json'
        state = json.loads(path.read_text())
        if problem == 'output_format':
            state['playlist']['sample_rate'] = 0
        elif problem == 'asset_metadata':
            for asset in state['assets'].values():
                asset['frames'] = 0
        elif problem == 'output_limits':
            state['render_limits']['max_samples'] = 1
        elif problem == 'wrong_output_format':
            state['playlist']['sample_rate'] = 24000
        else:
            context_path = project / 'turns/turn_fixture/context.json'
            context = json.loads(context_path.read_text())
            context['renders'][0]['path'] = str(project / 'renders/missing.wav')
            write_json(context_path, context)
        write_json(path, state)
        return done
    monkeypatch.setattr(launcher.subprocess, 'run', run)
    result = launcher.run_with_client(prepared, case['config_path'])
    assert result['status'] == 'failed'
    assert result['failures']
    assert not (Path(result['run_directory']) / 'predictions.json').exists()


def execute_fixture(launcher, case, monkeypatch, **options):
    prepared = launcher.prepare_run(case['config_path'])
    client = case['tmp'] / 'remote-client.json'
    write_json(client, {'fixture': True})
    calls = []
    def run(argv, **kwargs):
        calls.append((argv, kwargs['cwd']))
        return agent_result(argv, **kwargs, **options)
    monkeypatch.setattr(launcher.subprocess, 'run', run)
    result = launcher.run_with_client(prepared, client)
    return result, calls


def test_launch_uses_one_argument_array_and_preserves_metadata(launcher, case, monkeypatch):
    result, calls = execute_fixture(launcher, case, monkeypatch)
    assert len(calls) == 1
    argv, cwd = calls[0]
    assert argv == ['./run', '--config', str(case['tmp'] / 'remote-client.json'), 'run',
                    '--audio', str(case['audio']), '--instruction',
                    '  Make this cheerful; $(do-not-execute) "保留"\n',
                    '--output-dir', str(Path(result['run_directory']) / 'project')]
    assert Path(cwd) == Path(launcher.__file__).resolve().parents[1]
    assert result['status'] == 'agent_completed'
    assert result['cloud_execution']['status'] == 'unverified'
    assert result['local_restart_reuse']['status'] == 'unverified'
    assert result['output_audio']['sample_rate'] == 48000
    assert result['output_audio']['channels'] == 2
    assert result['model_output_audio'][0]['sample_rate'] == 24000
    predictions = json.loads((Path(result['run_directory']) / 'predictions.json').read_text())
    assert len(predictions) == 1
    assert predictions[0]['id'] == 'selected'
    assert predictions[0]['messages'][:-1] == case['sample']['messages']
    assert predictions[0]['messages'][-1]['content'][0]['audio_url'] == result['output_audio']['path']
    assert json.loads(case['metadata'].read_text())[1] == case['sample']


@pytest.mark.parametrize('exit_code,status', [(2, 'completed'), (0, 'incomplete'), (0, 'agent_error')])
def test_process_or_completion_failure_keeps_logs_and_has_no_prediction(
        launcher, case, monkeypatch, exit_code, status):
    result, _ = execute_fixture(launcher, case, monkeypatch, exit_code=exit_code, status=status)
    assert result['status'] == 'failed'
    assert result['agent']['exit_code'] == exit_code
    assert result['agent']['status'] == status
    assert result['failures']
    run = Path(result['run_directory'])
    assert (run / 'agent.stderr.log').read_text() == 'fixture stderr\n'
    assert (run / 'sample.json').is_file()
    assert not (run / 'predictions.json').exists()


def test_python_does_not_count_as_cloud_edit(launcher, case, monkeypatch):
    result, _ = execute_fixture(launcher, case, monkeypatch, tool='run_python')
    assert result['status'] == 'failed'
    assert result['cloud_execution']['status'] == 'unverified'
    assert any('AuK-edit-tool' in error for error in result['failures'])


@pytest.mark.parametrize('verdict', ['fail', 'uncertain', 'judge_error'])
def test_completed_audio_does_not_promote_quality_verdict(launcher, case, monkeypatch, verdict):
    result, _ = execute_fixture(launcher, case, monkeypatch, review_status=verdict)
    assert result['agent']['status'] == 'completed'
    assert result['quality_review']['agent_verdict'] == verdict
    assert result['quality_review']['status'] == 'recorded'
    assert result['validation_status'] == 'pending'


def test_invalid_output_audio_fails_even_with_completed_report(launcher, case, monkeypatch):
    prepared = launcher.prepare_run(case['config_path'])
    def run(argv, **kwargs):
        done = agent_result(argv, **kwargs)
        project_report = json.loads((Path(argv[9]) / 'report.json').read_text())
        sf.write(project_report['output_path'], np.array([np.nan]), 48000, subtype='FLOAT')
        return done
    monkeypatch.setattr(launcher.subprocess, 'run', run)
    result = launcher.run_with_client(prepared, case['config_path'])
    assert result['status'] == 'failed'
    assert any('finite' in error for error in result['failures'])


def test_missing_local_asset_fails_project_validation(launcher, case, monkeypatch):
    prepared = launcher.prepare_run(case['config_path'])
    def run(argv, **kwargs):
        done = agent_result(argv, **kwargs)
        path = Path(argv[9]) / 'project.json'
        state = json.loads(path.read_text())
        state['assets'][state['original_sample_id']]['file_path'] = '/cloud-only/input.wav'
        write_json(path, state)
        return done
    monkeypatch.setattr(launcher.subprocess, 'run', run)
    result = launcher.run_with_client(prepared, case['config_path'])
    assert result['status'] == 'failed'
    assert any('local project' in error for error in result['failures'])


def test_cli_start_error_is_recorded_without_discarding_input(launcher, case, monkeypatch):
    prepared = launcher.prepare_run(case['config_path'])
    def fail(*args, **kwargs):
        raise OSError('launch unavailable')
    monkeypatch.setattr(launcher.subprocess, 'run', fail)
    result = launcher.run_with_client(prepared, case['config_path'])
    assert result['status'] == 'failed'
    assert result['agent']['exit_code'] is None
    assert any('launch unavailable' in error for error in result['failures'])
    assert Path(result['report_path']).is_file()
