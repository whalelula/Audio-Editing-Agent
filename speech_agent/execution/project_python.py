"""Run model-authored Python on an isolated, transactional view of one Project."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from speech_agent.audio import Project
from speech_agent.audio.storage import write_json


def _sandbox(project, directory):
    """Expose the installed compute stack, audio SDK and this staged project only."""
    sdk = Path(__file__).resolve().parents[1]
    packages = Path(sysconfig.get_path('purelib'))
    sandbox_packages = Path('/runtime') / packages.relative_to(sys.prefix)
    args = ['bwrap', '--unshare-all', '--unshare-net', '--die-with-parent', '--new-session',
            '--cap-drop', 'ALL', '--clearenv', '--setenv', 'OPENBLAS_NUM_THREADS', '1',
            '--setenv', 'OMP_NUM_THREADS', '1', '--setenv', 'HOME', '/tmp',
            '--tmpfs', '/tmp', '--chdir', '/tmp', '--dev', '/dev', '--proc', '/proc',
            '--ro-bind', '/lib', '/lib', '--ro-bind-try', '/lib64', '/lib64',
            '--ro-bind', sys.executable, '/runtime/bin/python',
            '--ro-bind', str(Path(sys.prefix) / 'lib'), '/runtime/lib',
            '--tmpfs', str(sandbox_packages)]
    for pattern in ('numpy', 'numpy.libs', 'scipy', 'scipy.libs', 'soundfile.py', '_soundfile.py',
                    '_soundfile_data', '_cffi_backend*.so', 'pydantic', 'pydantic_core',
                    'typing_extensions.py', 'annotated_types', 'typing_inspection'):
        for entry in packages.glob(pattern):
            args.extend(['--ro-bind', str(entry), str(sandbox_packages / entry.name)])
    args.extend(['--remount-ro', str(sandbox_packages),
                 '--ro-bind', str(sdk / 'audio'), '/sdk/speech_agent/audio',
                 '--ro-bind', str(sdk / 'perception/features.py'), '/sdk/speech_agent/perception/features.py',
                 '--ro-bind', str(Path(__file__).with_name('project_python_child.py')), '/child.py',
                 '--ro-bind', str(project.root), '/project',
                 '--ro-bind', str(directory / 'script.py'), '/script.py',
                 '--bind', str(directory / 'upload.wav'), '/upload.wav'])
    if project.ffmpeg_path:
        args.extend(['--ro-bind', str(project.ffmpeg_path), '/ffmpeg'])
    return args + ['/runtime/bin/python', '-I', '-B', '-S', '/child.py']


# Only the broker can modify the staged Project. Never interpret a child-supplied path
# or state file in the backend, even if the script writes its own protocol messages.
_CLIP_METHODS = {'add_clip', 'update_clip', 'replace_clip', 'remove_clip',
                 'set_clip_automation', 'set_crossfade'}


def _serve(directory, settings):
    import soundfile as sf
    from speech_agent.audio.dsp import validate_output
    from speech_agent.audio.process import DSPProcess

    project = Project(directory / 'project')
    project.ffmpeg_path = settings['ffmpeg_path']
    renders = []
    # FFmpeg belongs to the outer timed broker process group.
    render_process = DSPProcess(own_group=False)
    available = settings['turn_renders']
    if os.environ.get('SPEECH_AGENT_NO_BWRAP') == '1':
        sdk_parent = str(Path(__file__).resolve().parents[2])
        child_env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                     'SPEECH_PY_SDK': sdk_parent, 'SPEECH_PY_PROJECT': str(project.root),
                     'SPEECH_PY_SCRIPT': str(directory / 'script.py'),
                     'SPEECH_PY_UPLOAD': str(directory / 'upload.wav'),
                     'SPEECH_PY_FFMPEG': str(project.ffmpeg_path or '')}
        child_cmd = [sys.executable, '-B', str(Path(__file__).with_name('project_python_child.py'))]
        popen_kw = dict(cwd=str(directory), env=child_env)
    else:
        child_cmd = _sandbox(project, directory)
        popen_kw = {}
    with (directory / 'stderr').open('wb') as errors, subprocess.Popen(
            child_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=errors, **popen_kw) as child:
        try:
            finished = False
            operated = False
            while line := child.stdout.readline(1024 * 1024):
                if finished:
                    raise ValueError('Unexpected data after run_python result')
                if not line.endswith(b'\n'):
                    raise ValueError('run_python response exceeds 1 MiB or is incomplete. '
                                     'Return compact measurements and sample IDs instead of waveforms.')
                method, args, kwargs = json.loads(line)
                if method == 'result':
                    answer, = args
                    if not operated and not answer:
                        raise ValueError('No measurement returned. Assign the answer to result or print it.')
                    response = {'result': answer.get('result'), 'renders': renders}
                    if 'stdout' in answer:
                        response['stdout'] = answer['stdout']
                    finished = True
                    continue
                operated = True
                if method == 'import_asset':
                    # Copy from the single shared inode before inspecting or decoding it.
                    upload = directory / 'candidate.wav'
                    shutil.copyfile(directory / 'upload.wav', upload)
                    info = sf.info(upload)
                    if info.format not in {'WAV', 'WAVEX', 'RF64'}:
                        raise ValueError('project.import_asset expects a WAV file')
                    validate_output(info.samplerate, info.channels, info.frames, project.state['render_limits'])
                    value = project.import_asset(upload).sample_id
                elif method in _CLIP_METHODS:
                    value = getattr(project, method)(*args, **kwargs)
                    if method == 'replace_clip':
                        value = [clip.clip_id for clip in value]
                    elif method in {'add_clip', 'update_clip', 'set_clip_automation'}:
                        value = value.clip_id
                elif method == 'render_mix':
                    record = next((r for r in reversed(available)
                                   if r['playlist'] == project.state['playlist']), None)
                    if record is None:
                        record = project.export(dsp_process=render_process)
                        available.append(record)
                    if settings['worker'] and 'sample_id' not in record:
                        record['sample_id'] = project.import_asset(
                            project.root / 'renders' / (record['render_id'] + '.wav')).sample_id
                    renders.append(record)
                    value = record | {'path': '/project/renders/' + Path(record['path']).name}
                else:
                    raise ValueError(f'Unknown run_python project operation: {method}')
                child.stdin.write(json.dumps(value, allow_nan=False).encode() + b'\n')
                child.stdin.flush()
            if child.wait() or not finished:
                with (directory / 'stderr').open('rb') as log:
                    log.seek(max(0, log.seek(0, 2) - 4000))
                    raise ValueError(log.read().decode(errors='replace') or 'Missing run_python result')
        finally:
            if child.poll() is None:
                child.kill()
    write_json(directory / 'response.json', response)


def _publish(executor, staged, response):
    project, context = executor.project, executor.context
    before = project.state
    new_ids = [sid for sid in staged.state['assets'] if sid not in before['assets']]
    records = response['renders']
    registered = {r['render_id']: r for r in context.state['renders']}
    files = [Path(staged.state['assets'][sid]['file_path']) for sid in new_ids]
    additions = {}
    for record in records:
        relative = Path('renders') / (record['render_id'] + '.wav')
        record['path'] = str(project.root / relative)
        if record['render_id'] not in registered:
            additions[record['render_id']] = record
    files.extend(Path('renders') / (rid + '.wav') for rid in additions)
    linked = []
    previous_renders = len(context.state['renders'])
    upgraded = []
    try:
        for relative in files:
            target = project.root / relative
            os.link(staged.root / relative, target)
            linked.append(target)
        if additions or staged.state != before:
            project.state = staged.state
            project.save('python_executed', {'new_sample_ids': new_ids,
                                            'render_ids': [r['render_id'] for r in records]})
        for record in additions.values():
            context.record_render(record)
        for record in records:
            old = registered.get(record['render_id'])
            if old is not None and 'sample_id' in record and 'sample_id' not in old:
                upgraded.append(old)
                old['sample_id'] = record['sample_id']
                context.save('render_asset', {'render_id': old['render_id'], 'sample_id': old['sample_id']})
    except Exception:
        project.state = before
        write_json(project.root / 'project.json', before)
        del context.state['renders'][previous_renders:]
        for old in upgraded:
            old.pop('sample_id')
        context.save()
        for path in linked:
            path.unlink()
        raise
    output = response | {'new_sample_ids': new_ids}
    if records:
        output['render_id'] = records[-1]['render_id']
        if 'sample_id' in records[-1]:
            output['sample_id'] = records[-1]['sample_id']
    if 'call_id' in context.state:
        rendered = dict.fromkeys(r['sample_id'] for r in records)
        output['worker_audio'] = [dict(sample_id=sid, label='mix' if sid in rendered else 'sample')
                                  for sid in dict.fromkeys([*new_ids, *rendered])]
    return output


def run_project_python(executor, code):
    project = executor.project
    with project.lock, tempfile.TemporaryDirectory(dir=project.root / 'work', prefix='python_') as temp:
        directory = Path(temp)
        stage = directory / 'project'
        state = project.snapshot()
        for name in ('assets', 'midi', 'renders'):
            (stage / name).mkdir(parents=True)
        # Hard links are exposed only through a read-only mount. New files and
        # mutable metadata stay private until the broker and script both succeed.
        for asset in state['assets'].values():
            relative = asset['file_path']
            os.link(project.root / relative, stage / relative)
        for midi in state['midi_assets'].values():
            for field in ('notes_path', 'midi_path'):
                relative = midi[field]
                os.link(project.root / relative, stage / relative)
        for path in (project.root / 'renders').glob('*.wav'):
            os.link(path, stage / 'renders' / path.name)
        write_json(stage / 'project.json', state)
        (directory / 'upload.wav').touch()
        (directory / 'script.py').write_text(code)
        settings = {'worker': 'call_id' in executor.context.state, 'ffmpeg_path': project.ffmpeg_path,
                    'turn_renders': executor.context.state['renders']}
        # The timed process owns both the trusted broker and its isolated child.
        # A blocked numerical calculation or backend render is aborted as one unit.
        env_root = str(Path(__file__).resolve().parents[2])
        command = [sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); '
                   'from speech_agent.execution.project_python import _serve; '
                   'import json; from pathlib import Path; _serve(Path(sys.argv[2]), json.load(sys.stdin))',
                   env_root, temp]
        timeout = executor.config.get('limits', {}).get('python_timeout_seconds')
        if timeout is None:
            defaults = Path(__file__).resolve().parents[2] / 'config' / 'default.json'
            timeout = json.loads(defaults.read_text())['limits']['python_timeout_seconds']
        outcome = executor.dsp_process.run(command, input=json.dumps(settings).encode(), timeout=timeout)
        if outcome.returncode:
            raise ValueError(outcome.stderr.decode(errors='replace')[-4000:])
        executor.dsp_process.check_cancelled()
        # DSH's native tool-result contract requires zero to have a positive sign.
        response = json.loads((directory / 'response.json').read_text(),
                              parse_float=lambda value: float(value) or 0.0)
        return _publish(executor, Project(stage), response)

