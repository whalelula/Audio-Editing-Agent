"""Interpreter isolation shared by installed workers and dependency audits."""
import os


def isolated_python_environment(*source_paths):
    """Keep runtime/cache/device settings, but admit only explicit Python sources.

    Setting this in the child environment disables user .pth files before Python
    starts. Changing sys.path after startup would already be too late.
    """
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    if source_paths:
        env['PYTHONPATH'] = os.pathsep.join(str(path) for path in source_paths)
    return env
