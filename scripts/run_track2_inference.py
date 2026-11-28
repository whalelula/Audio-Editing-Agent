#!/usr/bin/env python3
"""Run Track 2 examples through one native multi-root session coordinator."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

import soundfile as sf

from speech_agent.configuration.loader import load_config, safe_config
from speech_agent.models.errors import redact_secrets


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_samples(settings):
    root = Path(settings['dataset_root']).resolve(strict=True)
    path = (root / settings['dataset_file']).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError('dataset_file must remain within dataset_root')
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or len(rows) != settings['expected_count']:
        raise ValueError('Dataset row count differs from expected_count')
    seen = set()
    for row in rows:
        identifier = row['id']
        if (not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', identifier)
                or identifier in seen):
            raise ValueError('IDs must be unique safe filename strings')
        seen.add(identifier)
        if not row['messages']:
            raise ValueError(f'{identifier}: empty messages')
        for message in row['messages']:
            if message['role'] != 'user' or not isinstance(message['content'], list):
                raise ValueError(f'{identifier}: expected user content')
            text_count = audio_count = 0
            for part in message['content']:
                if part['type'] == 'text' and isinstance(part['text'], str) and part['text'].strip():
                    text_count += 1
                elif part['type'] == 'audio' and isinstance(part['audio_url'], str):
                    audio = (root / part['audio_url']).resolve(strict=True)
                    if not audio.is_relative_to(root) or not audio.is_file():
                        raise ValueError(f'{identifier}: audio reference escapes dataset')
                    audio_count += 1
                else:
                    raise ValueError(f'{identifier}: unsupported content part')
            if not text_count or not audio_count:
                raise ValueError(f'{identifier}: each turn requires text and audio')
    return rows


def git_identity(repository):
    def git(*arguments):
        return subprocess.check_output(['git', '-C', str(repository), *arguments], text=True).strip()
    branch = git('branch', '--show-current')
    return dict(branch=branch, worktree=str(Path(repository).resolve()),
                worktree_name=Path(repository).resolve().name, head=git('rev-parse', 'HEAD'),
                dirty=bool(git('status', '--porcelain')))


def export_audio(source, destination, ffmpeg_path):
    """Only encode the adopted final audio; never truncate or select candidates."""
    source, destination = Path(source), Path(destination)
    info = sf.info(source)
    if not 0 < info.duration <= 300:
        raise ValueError('Final audio duration must be >0 and <=300 seconds')
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.stem + '.pending.wav')
    subprocess.run([str(ffmpeg_path), '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
                    '-i', str(source), '-vn', '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
                    str(pending)], check=True, capture_output=True, text=True)
    result = sf.info(pending)
    if (result.format != 'WAV' or result.samplerate != 16000 or result.channels != 1
            or result.subtype != 'PCM_16' or not 0 < result.duration <= 300):
        raise ValueError('Encoded audio does not meet the official WAV contract')
    pending.rename(destination)
    return dict(sample_rate=16000, channels=1, subtype='PCM_16', frames=result.frames,
                duration_seconds=result.duration, bytes=destination.stat().st_size)


def run_item(runtime, sample, dataset_root, results_root, config):
    root, results_root = Path(dataset_root), Path(results_root)
    started = time.monotonic()
    result = dict(id=sample['id'], status='agent_error', turns=[], started_unix=time.time(),
                  original_messages=sample['messages'])
    trace = results_root / 'traces'
    trace.mkdir(parents=True, exist_ok=True)
    try:
        first_refs = [p['audio_url'] for p in sample['messages'][0]['content'] if p['type'] == 'audio']
        distinct = list(dict.fromkeys(first_refs))
        session_id = runtime.create(audio=root / distinct[0],
            render_limits=config.get('render_limits'))
        handle = runtime.activate(session_id)
        project = handle.project
        assets = {distinct[0]: project.original_sample_id}
        result.update(session_id=session_id, root_id=handle.root_id, project_path=str(project.root))
        with (trace / (sample['id'] + '.events.jsonl')).open('x') as stream:
            def event(value):
                record = json.dumps(dict(observed_unix=time.time(), event=value), ensure_ascii=False)
                stream.write(redact_secrets(record, config) + '\n')
                stream.flush()
            for number, message in enumerate(sample['messages'], 1):
                ordered = []
                for part in message['content']:
                    if part['type'] == 'audio':
                        reference = part['audio_url']
                        if reference not in assets:
                            assets[reference] = project.import_asset(root / reference).sample_id
                        ordered.append(dict(audio_number=len(ordered) + 1, audio_url=reference,
                                            sample_id=assets[reference]))
                original_text = '\n'.join(p['text'] for p in message['content'] if p['type'] == 'text')
                instruction = original_text + '\n\nDataset audio attachments (ordered):\n' + json.dumps(ordered)
                if number > 1:
                    instruction += '\nApply this turn to the current adopted Playlist from the preceding turn; repeated attachments identify the original input and do not reset the project.'
                turn_started = time.monotonic()
                report = handle.execute(instruction, on_event=event)
                turn = dict(number=number, original_text=original_text, audio_mapping=ordered,
                            elapsed_seconds=time.monotonic() - turn_started, report=report)
                result['turns'].append(turn)
                conversation = runtime.conversation
                if conversation is not None:
                    result['dsh_pid'] = conversation._process.pid
                if report['status'] != 'completed' or not report['committed']:
                    result['status'] = report['status'] if report['status'] != 'completed' else 'incomplete'
                    result['skipped_turns'] = len(sample['messages']) - number
                    break
            else:
                source = report.get('output_path')
                if not source:
                    result.update(status='export_failed', error='Completed final turn has no adopted audio export')
                else:
                    try:
                        source = Path(source).resolve(strict=True)
                        if not source.is_relative_to(project.root.resolve()):
                            raise ValueError('Final export must belong to the bound project')
                        if project.state.get('current_output_path') != str(source):
                            raise ValueError('Final report does not point to the current adopted output')
                        relative = 'audio/' + sample['id'] + '.wav'
                        result['audio'] = export_audio(source, results_root / relative, config['dsp']['ffmpeg_path'])
                        result.update(status='completed', audio_path=relative, source_output_path=str(source))
                    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                        result.update(status='export_failed', error=redact_secrets(str(exc), config))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        result.update(status='agent_error', error=redact_secrets(f'{type(exc).__name__}: {exc}', config),
                      traceback=redact_secrets(traceback.format_exc(), config))
    result.update(elapsed_seconds=time.monotonic() - started, finished_unix=time.time())
    write_json(trace / (sample['id'] + '.json'), result)
    return result


def run_batch(runtime, samples, settings, results_root, config):
    results_root = Path(results_root)
    results = {}
    total = len(samples)
    write_json(results_root / 'progress.json', dict(finished=0, total=total, counts={}, updated_unix=time.time()))
    print(f'[0/{total}] START parallelism={settings["parallelism"]}', flush=True)
    with ThreadPoolExecutor(max_workers=settings['parallelism']) as pool:
        futures = {pool.submit(run_item, runtime, row, settings['dataset_root'], results_root, config): row['id']
                   for row in samples}
        for future in as_completed(futures):
            result = future.result()
            results[result['id']] = result
            counts = dict(Counter(item['status'] for item in results.values()))
            progress = dict(finished=len(results), total=total, counts=counts, latest=result['id'],
                            latest_elapsed_seconds=result['elapsed_seconds'], updated_unix=time.time())
            write_json(results_root / 'progress.json', progress)
            print(f'[{len(results)}/{total}] {result["id"]} elapsed={result["elapsed_seconds"]:.1f}s '
                  f'status={result["status"]}', flush=True)
    return [results[row['id']] for row in samples]


def finalize_batch(samples, results, results_root, archive_path):
    results_root, archive_path = Path(results_root), Path(archive_path)
    expected = [sample['id'] for sample in samples]
    by_id = {result['id']: result for result in results}
    if (len(results) != len(expected) or len(by_id) != len(expected) or set(by_id) != set(expected)
            or any(result['status'] not in {'completed', 'incomplete', 'uncertain', 'agent_error',
                                           'cancelled', 'export_failed'} for result in results)):
        raise ValueError('Archive is allowed only after every dataset ID has a terminal result')
    if archive_path.exists():
        raise FileExistsError(archive_path)
    rows, missing = [], []
    for identifier in expected:
        result = by_id[identifier]
        if result['status'] != 'completed':
            missing.append(identifier)
            continue
        relative = 'audio/' + identifier + '.wav'
        if result['audio_path'] != relative:
            raise ValueError('Unexpected submission audio path')
        path = results_root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError('Submission audio must be a regular file')
        info = sf.info(path)
        if (info.format != 'WAV' or info.samplerate != 16000 or info.channels != 1
                or info.subtype != 'PCM_16' or not 0 < info.duration <= 300):
            raise ValueError(f'{identifier}: invalid submission audio')
        rows.append(dict(id=identifier, audio_path=relative))
    with (results_root / 'submission.jsonl').open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    payload_bytes = (results_root / 'submission.jsonl').stat().st_size + sum(
        (results_root / row['audio_path']).stat().st_size for row in rows)
    summary = dict(finished=len(results), total=len(samples), counts=dict(Counter(r['status'] for r in results)),
                   missing_ids=missing, submission_rows=len(rows), submission_payload_bytes=payload_bytes,
                   submission_valid=not missing and payload_bytes <= 2 * 1024 ** 3,
                   archive_path=str(archive_path), copy_status='ready', finished_unix=time.time())
    write_json(results_root / 'run_meta.json', summary)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(results_root, archive_path)
    summary['copy_status'] = 'completed'
    write_json(archive_path / 'run_meta.json', summary)
    write_json(results_root / 'run_meta.json', summary)
    return summary


def read_settings(path):
    path = Path(path).resolve(strict=True)
    settings = json.loads(path.read_text())
    for key in ('dataset_root', 'runtime_root', 'output_root', 'archive_root', 'deployment_manifest'):
        value = Path(os.path.expandvars(settings[key])).expanduser()
        settings[key] = str((path.parent / value).resolve())
    if type(settings['parallelism']) is not int or settings['parallelism'] < 1:
        raise ValueError('parallelism must be a positive integer')
    if type(settings['expected_count']) is not int or settings['expected_count'] < 1:
        raise ValueError('expected_count must be a positive integer')
    runtime = Path(settings['runtime_root']).resolve(strict=True)
    installed_runtime = Path(load_config()['dsh']['runtime_dir']).resolve(strict=True)
    output = Path(settings['output_root'])
    if runtime != installed_runtime or not output.is_relative_to(runtime):
        raise ValueError('output_root must be beneath the existing installed runtime')
    archive = Path(settings['archive_root'])
    if archive.is_relative_to(output) or output.is_relative_to(archive):
        raise ValueError('Archive and runtime output roots must be separate')
    return settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--prepare-only', action='store_true', help='Validate data, client and installation; no inference')
    args = parser.parse_args(argv)
    settings = read_settings(args.config)
    samples = load_samples(settings)
    identity = git_identity(REPOSITORY)
    label = re.sub(r'[^A-Za-z0-9_-]+', '-', identity['branch'] or 'detached-' + identity['head'][:12])
    worktree = re.sub(r'[^A-Za-z0-9_-]+', '-', identity['worktree_name'])
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + label + '_' + worktree
    run_root = Path(settings['output_root']) / name
    results_root = run_root / 'results'
    results_root.mkdir(parents=True)
    archive = Path(settings['archive_root']) / name
    from scripts.run_mmae_one import verified_client
    report = dict(deployment={'manifest_path': settings['deployment_manifest']},
                  cloud_execution={'expected_engine': 'sam'}, run_directory=str(results_root))
    client = verified_client(report)
    config = load_config(client)
    if Path(sys.executable).resolve() != Path(config['_installation']['main_python']).resolve():
        raise ValueError('Run with the installed main_python interpreter')
    from speech_agent.installation.runtime import preflight
    preflight(config)
    write_json(results_root / 'batch-config.json', settings)
    write_json(results_root / 'client-config.sanitized.json', safe_config(config))
    write_json(results_root / 'git-identity.json', identity)
    metadata = dict(name=name, runtime_root=str(run_root), results_root=str(results_root),
                    sessions_root=str(run_root / 'sessions'), archive_path=str(archive),
                    expected_count=len(samples), parallelism=settings['parallelism'],
                    turns=dict(Counter(len(row['messages']) for row in samples)),
                    local_dataset_revision='unrecorded', git=identity, driver_pid=os.getpid(),
                    prepared_only=args.prepare_only, started_unix=time.time())
    write_json(results_root / 'launch.json', metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    if args.prepare_only:
        return 0
    from speech_agent.execution.session_store import SessionStore
    from speech_agent.execution.sessions import SessionCoordinator
    from speech_agent.interfaces.http import backend
    from speech_agent.models.lifecycle import prepared_model_services
    store = SessionStore(run_root / 'sessions')
    with prepared_model_services(config) as services, SessionCoordinator(store, config, backend_factory=backend) as runtime:
        write_json(results_root / 'service-readiness.json', safe_config(services))
        results = run_batch(runtime, samples, settings, results_root, config)
    summary = finalize_batch(samples, results, results_root, archive)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary['submission_valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
