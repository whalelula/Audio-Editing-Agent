"""YuE2-only immutable crop creation; no legacy ABC timing is consulted."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from speech_agent.audio.storage import new_id, write_json
from speech_agent.python_environment import isolated_python_environment


def match_crop(service, sample_id, reference_sample_id=None, **options):
    import soundfile as sf
    from speech_agent.audio import cens_match

    current = service.operations.all_for_sample(
        sample_id, tool='YuE2-edit-tool', turn_id=service.context.id)
    origin = service.operations.for_sample(
        sample_id, tool='YuE2-edit-tool',
        turn_id=service.context.id if current else None)
    if not origin or origin['tool'] != 'YuE2-edit-tool':
        raise ValueError('YuE2-match-crop-tool only accepts direct YuE2-edit-tool outputs')
    source_id = origin.get('input_sample_id') or (origin.get('duration_context') or {}).get('source_sample_id')
    if not source_id:
        raise ValueError('YuE2 generation has no bound original audio; text-only generation cannot be matched')
    reference_sample_id = reference_sample_id or source_id
    if reference_sample_id != source_id:
        raise ValueError('Reference must be the original audio bound to this YuE2 generation')
    source = service.project.sample(reference_sample_id)
    candidate = service.project.sample(sample_id)
    target_frames = round(len(source.data) * candidate.sample_rate / source.sample_rate)
    if len(candidate.data) == target_frames:
        return dict(status='not_needed', attempted=False, sample_id=sample_id,
                    input_sample_id=sample_id, reference_sample_id=reference_sample_id,
                    reason='no_duration_difference', crop_applied=False)
    # ToolExecutor holds the project lock across lookup and publication.
    service.dsp_process.check_cancelled()
    parameters = cens_match.DEFAULTS | options
    for row in service.operations.all_for_input(sample_id, tool='YuE2-match-crop-tool'):
        alignment = row.get('alignment') or {}
        if (row.get('reference_sample_id') != reference_sample_id
                or alignment.get('method') != cens_match.METHOD
                or alignment.get('parameters') != parameters
                or alignment.get('status') != 'matched'
                or alignment.get('crop_applied') is not True):
            continue
        cropped_id = row['outputs']['sample']
        asset = service.project.state['assets'].get(cropped_id)
        if asset is None or not (service.project.root / asset['file_path']).is_file():
            continue
        return dict(alignment, duration_preparation=service.durations.for_sample(cropped_id))

    directory = service.project.root/'work'/new_id('yue2_cens')
    directory.mkdir()
    request = dict(reference_path=str(source.file_path), generated_path=str(candidate.file_path),
                   output_dir=str(directory), **options)
    env = isolated_python_environment()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[key] = '1'
    process = service.dsp_process.run(
        [sys.executable, '-I', str(Path(cens_match.__file__).resolve())],
        input=json.dumps(request).encode(), timeout=300, env=env)
    if process.returncode:
        raise RuntimeError('CENS DTW analysis failed: ' + process.stderr.decode(errors='replace')[-2000:])
    result = json.loads(process.stdout)
    result.update(input_sample_id=sample_id, reference_sample_id=reference_sample_id)
    result['alignment_path'] = str((directory/'alignment.json').relative_to(service.project.root))
    if result['status'] != 'matched':
        result['crop_applied'] = False
        write_json(directory/'alignment.json', result)
        return result
    start, end = result['start_frame'], result['end_frame']
    if not 0 <= start < end <= len(candidate.data) or end - start != target_frames:
        raise ValueError('CENS DTW bounds are invalid; original is unchanged')
    # Read the exact original-rate, original-channel samples. Never resample the output.
    output_path = directory/'matched.wav'
    sf.write(output_path, candidate.data[start:end], candidate.sample_rate, subtype='FLOAT')
    service.dsp_process.check_cancelled()
    cropped = service.project.import_asset(output_path)
    result.update(sample_id=cropped.sample_id, duration=cropped.duration, crop_applied=True,
                  sample_rate=cropped.sample_rate, channels=cropped.channels)
    write_json(directory/'alignment.json', result)
    service.operations.record('YuE2-match-crop-tool', 'cens_dtw_crop',
        {'sample': cropped.sample_id}, input_sample_id=sample_id,
        reference_sample_id=reference_sample_id, parameters=options,
        alignment=result, turn_id=service.context.id)
    result['duration_preparation'] = service.durations.for_sample(cropped.sample_id)
    return result
