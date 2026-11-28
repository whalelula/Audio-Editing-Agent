#!/usr/bin/env python3
"""Submit one complete MMAE input through the existing local Agent CLI.

Preparation and Agent completion are not cloud/quality/reuse acceptance. All
unverified checks remain explicit in mmae-validation-report.json.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import filecmp
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
from speech_agent.configuration.loader import safe_config

PATH_FIELDS = ('metadata', 'audio_root', 'deployment_manifest', 'output_root')
EDIT_TOOLS = {'auk': 'AuK-edit-tool', 'stable_audio': 'StableAudio-edit-tool',
              'ace_step': 'ACEStep-edit-tool', 'sam': 'sam-separation-tool'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                          encoding='utf-8')


def audio_info(path):
    """Decode the whole file; a valid header alone does not prove usable audio."""
    path = Path(path).resolve()
    with sf.SoundFile(path) as stream:
        if stream.frames <= 0 or stream.samplerate <= 0 or stream.channels <= 0:
            raise ValueError(f'Audio must be nonempty: {path}')
        frames, peak = 0, 0.0
        for block in stream.blocks(blocksize=65536, dtype='float32', always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError(f'Audio samples must be finite: {path}')
            frames += len(block)
            peak = max(peak, float(np.max(np.abs(block))))
        if frames != stream.frames:
            raise ValueError(f'Audio decoding was incomplete: {path}')
        return dict(path=str(path), frames=frames, sample_rate=stream.samplerate,
                    channels=stream.channels, duration_seconds=frames / stream.samplerate,
                    subtype=stream.subtype, format=stream.format, peak=peak)


def load_settings(path):
    path = Path(path).resolve()
    config = read_json(path)
    required = {*PATH_FIELDS, 'sample_id', 'expected_cloud_engine'}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError('Task config must contain exactly: ' + ', '.join(sorted(required)))
    if not isinstance(config['sample_id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]+', config['sample_id']):
        raise ValueError('sample_id must be a nonempty ID, not a path')
    if config['expected_cloud_engine'] not in EDIT_TOOLS:
        raise ValueError('Unsupported expected_cloud_engine')
    for field in PATH_FIELDS:
        value = config[field]
        if not isinstance(value, str) or not value.strip() or '<' in value or '>' in value:
            raise ValueError(f'{field} must be an explicit filesystem path')
        resolved = Path(os.path.expandvars(value)).expanduser()
        config[field] = str((resolved if resolved.is_absolute() else path.parent / resolved).resolve())
    return config


def select_sample(config):
    records = read_json(config['metadata'])
    if not isinstance(records, list):
        raise ValueError('MMAE metadata must be a JSON list')
    matches = [record for record in records if isinstance(record, dict)
               and record.get('id') == config['sample_id']]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one record for sample_id {config['sample_id']}; found {len(matches)}")
    record = matches[0]
    messages = record.get('messages')
    if (not isinstance(messages, list) or len(messages) != 1
            or not isinstance(messages[0], dict) or messages[0].get('role') != 'user'):
        raise ValueError('Only one user turn is supported')
    content = messages[0].get('content')
    if not isinstance(content, list) or len(content) != 2 or not all(isinstance(x, dict) for x in content):
        raise ValueError('Exactly one text item and one audio item are required')
    text_items = [x for x in content if x.get('type') == 'text']
    audio_items = [x for x in content if x.get('type') == 'audio']
    if len(text_items) != 1 or len(audio_items) != 1:
        raise ValueError('Exactly one text item and one audio item are required')
    instruction = text_items[0].get('text')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('The original instruction must be nonempty text')
    url = audio_items[0].get('audio_url')
    if not isinstance(url, str) or not url or '://' in url:
        raise ValueError('audio_url must be a local path under audio_root')
    root = Path(config['audio_root']).resolve(strict=True)
    audio = (root / url).resolve()
    if not audio.is_relative_to(root):
        raise ValueError('Input audio must remain under the explicit audio_root')
    if not audio.is_file():
        raise FileNotFoundError(f'Input audio is missing under audio_root: {audio}')
    return dict(record=record, instruction=instruction, audio_url=url,
                audio_path=str(audio), audio=audio_info(audio))


def save_report(report):
    write_json(report['report_path'], report)
    return report


def prepare_run(config_path, *, output_dir=None):
    config = load_settings(config_path)
    root = Path(config['output_root'])
    name = 'mmae-one-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ-') + config['sample_id']
    directory = Path(output_dir).resolve() if output_dir is not None else root / name
    if not directory.is_relative_to(root) or directory == root:
        raise ValueError('Run directory must be a new child of output_root')
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'run-config.json', config)
    report = dict(schema_version=1, status='prepared', validation_status='pending',
                  created_at=datetime.now(timezone.utc).isoformat(),
                  sample_id=config['sample_id'], metadata=config['metadata'], audio_root=config['audio_root'],
                  run_directory=str(directory), report_path=str(directory / 'mmae-validation-report.json'),
                  project_path=str(directory / 'project'), instruction=None, input_audio=None,
                  output_audio=None, model_output_audio=[],
                  deployment={'manifest_path': config['deployment_manifest'], 'status': 'not_checked'},
                  agent={'exit_code': None, 'status': 'not_started', 'command': None},
                  cloud_execution={'status': 'unverified', 'expected_engine': config['expected_cloud_engine'],
                                   'operations': [], 'request_evidence': []},
                  transcription={'status': 'unverified', 'records': []},
                  prompt_enhancement={'status': 'unverified', 'evidence': []},
                  quality_review={'status': 'unverified', 'agent_verdict': None},
                  local_restart_reuse={'status': 'unverified'},
                  official_mmae_scoring='not_run', failures=[],
                  unverified=['live_service_identity', 'cloud_inference_and_request_correlation',
                              'deepseek_prompt_enhancement', 'editing_quality', 'local_restart_reuse'])
    try:
        selected = select_sample(config)
        write_json(directory / 'sample.json', selected['record'])
        write_json(directory / 'selection.json', {k: v for k, v in selected.items() if k != 'record'})
        report.update(instruction=selected['instruction'], input_audio=selected['audio'])
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        report['status'] = 'failed'
        report['failures'].append(f'{type(exc).__name__}: {exc}')
    return save_report(report)


def local_file(project, value):
    if not isinstance(value, str) or not value:
        raise ValueError('Missing local project file reference')
    path = (project / value).resolve()
    if not path.is_relative_to(project) or not path.is_file():
        raise ValueError(f'File is not available inside the local project: {path}')
    return path


def collect_result(report):
    """Inspect local evidence without inferring cloud execution from tool names."""
    from speech_agent.audio import Project
    from speech_agent.audio.dsp import validate_output

    project = Path(report['project_path'])
    agent_report = read_json(project / 'report.json')
    report['agent']['status'] = agent_report.get('status')
    report['agent']['report_path'] = str(project / 'report.json')
    review = agent_report.get('review')
    if isinstance(review, dict):
        report['quality_review'] = dict(status='recorded', agent_verdict=review.get('status'), record=review)
    if report['agent']['exit_code'] != 0:
        report['failures'].append(f"Agent CLI exited with code {report['agent']['exit_code']}")
    if agent_report.get('status') != 'completed':
        report['failures'].append(f"Agent did not complete: {agent_report.get('status')}")
    if agent_report.get('instruction') != report['instruction']:
        report['failures'].append('Agent report instruction differs from the original MMAE instruction')
    if agent_report.get('output_path'):
        report['output_audio'] = audio_info(local_file(project, agent_report['output_path']))
    else:
        report['failures'].append('Agent has no output audio')
    state = Project(project)
    asset_audio = {sid: audio_info(local_file(project, asset['file_path']))
                   for sid, asset in state.state['assets'].items()}
    for sid, actual in asset_audio.items():
        if any(state.state['assets'][sid].get(key) != actual[key] for key in ('frames', 'sample_rate', 'channels')):
            raise ValueError(f'Project asset metadata differs from decoded audio: {sid}')
    frames = state.playlist.frame_count(state.state['assets'])
    validate_output(state.playlist.sample_rate, state.playlist.channels, frames,
                    state.state.get('render_limits', {}))
    expected_output = dict(frames=frames, sample_rate=state.playlist.sample_rate, channels=state.playlist.channels)
    if report['output_audio'] and any(report['output_audio'][key] != value for key, value in expected_output.items()):
        report['failures'].append('Output audio format or length differs from the current project playlist')
    original = asset_audio.get(state.original_sample_id)
    if original is None or not filecmp.cmp(report['input_audio']['path'], original['path'], shallow=False):
        report['failures'].append('The complete original input was not preserved in the local project')
    # Opening all clips also detects dangling asset references and invalid playback properties.
    clips = state.clips()
    required = ['runtime-config.json', 'environment.json', 'operations.jsonl', 'logs/dsh-events.jsonl']
    for relative in required:
        local_file(project, relative)
    operations = [json.loads(line) for line in (project / 'operations.jsonl').read_text().splitlines() if line.strip()]
    expected_tool = EDIT_TOOLS[report['cloud_execution']['expected_engine']]
    matching = [op for op in operations if op.get('tool') == expected_tool]
    report['cloud_execution']['operations'] = matching
    if not matching:
        report['failures'].append(f'No {expected_tool} operation; DSP/export alone is not the required edit')
    used = {clip.source.sample_id for clip in clips}
    for _ in range(len(operations)):
        for op in operations:
            if used.intersection(op.get('outputs', {}).values()):
                used.update(value for key in ('input_sample_id', 'reference_sample_id')
                            if (value := op.get(key)))
    produced = {sid for op in matching for sid in op.get('outputs', {}).values()}
    if matching and not used.intersection(produced):
        report['failures'].append('The expected model output is not used by the final playlist')
    for sid in sorted(produced):
        if sid not in asset_audio:
            report['failures'].append(f'Model output asset is missing: {sid}')
        else:
            report['model_output_audio'].append(asset_audio[sid])
    records, final_renders = [], []
    for context_path in sorted(project.glob('turns/turn_*/context.json')):
        context = read_json(context_path)
        records.extend(dict(record=record, context_path=str(context_path))
                       for record in context.get('transcripts', {}).values())
        for render in context.get('renders', []):
            audio_info(local_file(project, render['path']))
            if render.get('render_id') == agent_report.get('render_id'):
                final_renders.append(render)
    if len(final_renders) != 1 or final_renders[0]['playlist'] != state.playlist.snapshot():
        report['failures'].append('Final render is missing or does not represent the current playlist')
    elif report['output_audio'] and not filecmp.cmp(final_renders[0]['path'], report['output_audio']['path'], shallow=False):
        report['failures'].append('Final output differs from the retained completed render')
    report['transcription'] = dict(status='recorded' if records else 'unverified', records=records)
    if not any(isinstance(item['record'].get('transcript'), str) and item['record']['transcript'].strip()
               for item in records):
        report['failures'].append('No nonempty Qwen transcription was retained')
    # Raw model/request traces belong to the remote implementation, not a second transport here.
    report['evidence'] = dict(project_json=str(project / 'project.json'),
        operations=str(project / 'operations.jsonl'),
        work_files=[str(path) for path in sorted((project / 'work').rglob('*')) if path.is_file()],
        turn_contexts=[str(path) for path in sorted(project.glob('turns/turn_*/context.json'))],
        dsh_events=str(project / 'logs/dsh-events.jsonl'))


def run_with_client(report, client_config):
    """Internal launch boundary. The public CLI requires the deployment manifest gate."""
    directory = Path(report['run_directory'])
    client_config = Path(client_config).resolve(strict=True)
    command = ['./run', '--config', str(client_config), 'run', '--audio', report['input_audio']['path'],
               '--instruction', report['instruction'], '--output-dir', report['project_path']]
    report['agent']['command'] = command
    report['agent']['client_config_path'] = str(client_config)
    write_json(directory / 'command.json', {'cwd': str(REPOSITORY), 'argv': command})
    write_json(directory / 'client-config.sanitized.json', safe_config(read_json(client_config)))
    report['status'] = 'running'
    save_report(report)
    try:
        # Logs are files, so a long Agent turn does not accumulate unbounded captured output.
        with (directory / 'agent.stdout.log').open('x', encoding='utf-8') as stdout, \
             (directory / 'agent.stderr.log').open('x', encoding='utf-8') as stderr:
            done = subprocess.run(command, cwd=REPOSITORY, stdout=stdout, stderr=stderr,
                                  check=False, shell=False)
        report['agent']['exit_code'] = done.returncode
        collect_result(report)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, KeyboardInterrupt) as exc:
        report['failures'].append(f'{type(exc).__name__}: {exc}')
    try:
        collect_remote_evidence(report)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        report['failures'].append(f'Remote evidence: {type(exc).__name__}: {exc}')
    report['status'] = 'failed' if report['failures'] else 'agent_completed'
    if report['status'] == 'agent_completed':
        sample = read_json(directory / 'sample.json')
        messages = copy.deepcopy(sample['messages'])
        messages.append({'role': 'assistant', 'content': [
            {'type': 'audio', 'audio_url': report['output_audio']['path']}]})
        write_json(directory / 'predictions.json', [{'id': report['sample_id'], 'messages': messages}])
    return save_report(report)


def collect_remote_evidence(report):
    """Read stage-2 ArtifactClient receipts; do not query or resubmit requests."""
    project = Path(report['project_path'])
    deployment = report['deployment']
    matched = []
    for path in sorted(project.glob('work/**/remote-*/request.json')):
        receipt = read_json(path)
        evidence = {key: receipt[key] for key in ('engine', 'request_id', 'instance_id')}
        evidence.update(receipt_path=str(path), status='incomplete')
        report['cloud_execution']['request_evidence'].append(evidence)
        result_path = path.parent / 'artifacts/.transfer-result.json'
        complete_path = path.parent / 'complete.json'
        if not result_path.is_file() or not complete_path.is_file():
            continue
        result, complete = read_json(result_path), read_json(complete_path)
        service, transfer = result['metadata']['service'], result['metadata']['transfer']
        engine, rid = receipt['engine'], receipt['request_id']
        expected_instance = deployment.get('services', {}).get(engine, {}).get('instance_id')
        expected_snapshot = deployment.get('code', {}).get('snapshot_id')
        protocol = deployment.get('protocol_version')
        if (not expected_instance or not expected_snapshot or not protocol
                or receipt['instance_id'] != expected_instance
                or service['instance_id'] != expected_instance or service['engine'] != engine
                or complete.get('request_id') != rid or complete.get('complete') is not True
                or transfer.get('request_id') != rid or transfer.get('complete') is not True
                or transfer.get('transport') != 'ssh-forwarded-http' or service['request_id'] != rid
                or any(item.get('protocol_version') != protocol for item in (receipt, receipt['contract'], service, transfer))
                or any(item.get('deployment_id') != deployment.get('deployment_id')
                       or item.get('code_snapshot_id') != expected_snapshot for item in (receipt['contract'], service))):
            raise ValueError(f'Request {rid} does not match the deployment identity and complete transfer')
        artifacts = transfer.get('artifacts', [])
        if not artifacts:
            raise ValueError(f'Request {rid} has no downloaded artifacts')
        for artifact in artifacts:
            local = local_file(project, artifact['local_path'])
            if local.suffix.lower() == '.json':
                read_json(local)  # The transport rewrites JSON paths, so byte sizes may change.
            elif local.stat().st_size != artifact['size']:
                raise ValueError(f'Downloaded artifact size differs from its receipt: {local}')
            if local.suffix.lower() in {'.wav', '.flac'}:
                audio_info(local)
        evidence.update(status='recorded', result_path=str(result_path), service=service,
                        artifacts=artifacts, transcript=receipt.get('arguments', {}).get('transcript'))
        if engine == report['cloud_execution']['expected_engine']:
            matched.append(evidence)
            pe = result['metadata'].get('pe')
            if pe:
                report['prompt_enhancement']['evidence'].append(dict(request_id=rid, result_path=str(result_path), record=pe))
    if matched:
        report['cloud_execution']['status'] = 'recorded'
        report['cloud_execution']['actual_engine'] = report['cloud_execution']['expected_engine']
    elif deployment.get('deployment_id'):
        report['failures'].append('No completed remote request for the expected engine matches this deployment')
    if report['prompt_enhancement']['evidence']:
        report['prompt_enhancement']['status'] = 'recorded'


def endpoint_origin(value):
    parsed = urlsplit(value)
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Client endpoint must be an HTTP(S) URL without embedded credentials')
    return parsed.scheme, parsed.hostname, parsed.port


def verified_client(report):
    """Consume the stage-2 schema; do not introduce manifest aliases or a protocol."""
    from deployment.services.manifest import validate_manifest

    manifest = read_json(report['deployment']['manifest_path'])
    if not isinstance(manifest, dict):
        raise ValueError('deployment-manifest must be a JSON object')
    report['deployment']['status'] = manifest.get('status')
    validate_manifest(manifest, require_verified=True, verify_evidence=True)
    client = Path(manifest['client_config_path'])
    if not client.is_absolute() or not client.is_file():
        raise ValueError('deployment-manifest client_config_path must name an existing absolute file')
    settings = read_json(client)
    if not isinstance(settings, dict):
        raise ValueError('Client config must be a JSON object')
    if settings.get('model_services', {}).get('mode') != 'remote' or settings.get('qwen', {}).get('provider') != 'remote':
        raise ValueError('Client must explicitly select remote model_services and remote Qwen; local fallback is forbidden')
    endpoints = {'qwen': settings.get('qwen', {}).get('remote', {}).get('base_url'),
                 'deepseek': settings.get('dsh', {}).get('base_url')}
    for service, endpoint in endpoints.items():
        if not endpoint or endpoint_origin(endpoint) != endpoint_origin(manifest['services'][service]['client_url']):
            raise ValueError(f'Client {service} endpoint differs from the deployment SSH endpoint')
    connection_value = settings['model_services'].get('connection_file')
    if not isinstance(connection_value, str) or not connection_value:
        raise ValueError('Client remote connection_file is required')
    connection_path = Path(os.path.expandvars(connection_value)).expanduser()
    connection_path = (client.parent / connection_path).resolve()
    if connection_path != Path(manifest['connection_file']).resolve():
        raise ValueError('Client connection_file differs from the deployment manifest')
    connection = read_json(connection_path)
    if (connection.get('protocol_version') != manifest['protocol_version']
            or connection.get('deployment_id') != manifest['deployment_id']):
        raise ValueError('Client connection belongs to a different deployment or protocol')
    services = connection['services']
    if report['cloud_execution']['expected_engine'] not in services:
        raise ValueError('Expected engine is missing from the deployment connection file')
    for engine in EDIT_TOOLS.keys() & services.keys():
        service, declared = services[engine], manifest['services'][engine]
        contract = service['contract']
        if (service['instance_id'] != declared['instance_id'] or service['url'] != declared['client_url']
                or contract['engine'] != engine or contract['protocol_version'] != manifest['protocol_version']
                or contract['deployment_id'] != manifest['deployment_id']
                or contract['code_snapshot_id'] != manifest['code']['snapshot_id']):
            raise ValueError(f'Client {engine} connection does not match the deployment service identity')
    report['deployment'].update(deployment_id=manifest['deployment_id'], job_id=manifest['job']['id'],
        protocol_version=manifest['protocol_version'], image=manifest['image'], code=manifest['code'],
        services=manifest['services'], verification=manifest['verification'])
    write_json(Path(report['run_directory']) / 'deployment-manifest.sanitized.json', safe_config(manifest))
    return client


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Single-sample task JSON')
    parser.add_argument('--prepare-only', action='store_true', help='Validate full input; do not start Agent/services')
    parser.add_argument('--output-dir', type=Path, help='New run directory beneath configured output_root')
    args = parser.parse_args(argv)
    try:
        report = prepare_run(args.config, output_dir=args.output_dir)
        if report['status'] == 'prepared' and not args.prepare_only:
            try:
                client = verified_client(report)
                report = run_with_client(report, client)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                report['status'] = 'blocked'
                report['failures'].append(f'{type(exc).__name__}: {exc}')
                save_report(report)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if report['status'] in {'prepared', 'agent_completed'} else 2
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
