"""Inside the isolated interpreter. Project writes are requests to the trusted backend."""
import contextlib
import os
import json
from pathlib import Path
import resource
import shutil
import sys
import tempfile

# The sandbox deliberately starts with -I -S and only these installed packages.
_sdk = os.environ.get('SPEECH_PY_SDK', '/sdk')
sys.path[:0] = [_sdk, sys.prefix + '/lib/python%d.%d/site-packages' % sys.version_info[:2]]

import numpy as np
import soundfile as sf

from speech_agent.audio import Project, process_sample as _process_sample

channel = sys.stdout


def request(method, *args, **kwargs):
    packet = json.dumps([method, args, kwargs], allow_nan=False)
    print(packet, file=channel, flush=True)
    return json.loads(sys.stdin.readline())


class BoundProject(Project):
    def _call(self, method, *args, **kwargs):
        value = request(method, *args, **kwargs)
        self.state = json.loads((self.root / 'project.json').read_text())
        return value

    def import_asset(self, path):
        shutil.copyfile(path, os.environ.get('SPEECH_PY_UPLOAD', '/upload.wav'))
        return self.sample(self._call('import_asset'))

    def add_clip(self, source_id, **properties):
        return self.clip(self._call('add_clip', source_id, **properties))

    def update_clip(self, clip_id, **properties):
        return self.clip(self._call('update_clip', clip_id, **properties))

    def replace_clip(self, clip_id, source_ids):
        return [self.clip(cid) for cid in self._call('replace_clip', clip_id, source_ids)]

    def remove_clip(self, clip_id):
        return self._call('remove_clip', clip_id)

    def set_clip_automation(self, clip_id, parameter, points):
        return self.clip(self._call('set_clip_automation', clip_id, parameter, points))

    def set_crossfade(self, out_clip_id, in_clip_id, duration_seconds, curve='equal_power'):
        return self._call('set_crossfade', out_clip_id, in_clip_id, duration_seconds, curve)

    def render_mix(self):
        return self._call('render_mix')


def json_scalar(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f'Unsupported result type: {type(value).__name__}')


def main():
    # Limit an individual generated file, including the shared WAV upload slot.
    project = BoundProject(os.environ.get('SPEECH_PY_PROJECT', '/project'))
    file_limit = project.state['render_limits']['max_samples'] * 8 + 1048576
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    _ff = os.environ.get('SPEECH_PY_FFMPEG', '/ffmpeg')
    project.ffmpeg_path = _ff if _ff and Path(_ff).exists() else None

    def process_sample(source, **kwargs):
        return _process_sample(source, ffmpeg_path=project.ffmpeg_path,
                               limits=project.state['render_limits'], **kwargs)

    scope = dict(project=project, render_mix=project.render_mix, process_sample=process_sample,
                 np=np, sf=sf, Path=Path)
    with tempfile.TemporaryFile(mode='w+', encoding='utf-8') as log:
        try:
            with contextlib.redirect_stdout(log):
                exec(compile(Path(os.environ.get('SPEECH_PY_SCRIPT', '/script.py')).read_text(), '<run_python>', 'exec'), scope)
        finally:
            log.seek(0)
            printed = log.read(4000)
            if log.read(1):
                printed += '\n[truncated]'
            if printed:
                print(printed, file=sys.stderr, end='')
    answer = {'result': scope['result']} if 'result' in scope else {}
    if printed:
        answer['stdout'] = printed
    try:
        packet = json.dumps(['result', [answer], {}], allow_nan=False, default=json_scalar)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Invalid run_python result ({exc}). Assign finite JSON to result. '
                         'Use .sample_id or .clip_id for project objects, .tolist() for small arrays, '
                         'and None with a reason for an undefined measurement.') from None
    print(packet, file=channel, flush=True)


if __name__ == '__main__':
    main()

