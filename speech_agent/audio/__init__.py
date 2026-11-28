"""Direct Python audio API; file IO and DSP are loaded only when requested."""
from .types import AudioSample, AudioClip, Playlist

__all__ = ['AudioSample', 'AudioClip', 'Playlist', 'Project', 'process_sample', 'render_clip', 'render_clips']


def __getattr__(name):
    if name == 'Project':
        from .project import Project
        return Project
    if name in {'process_sample', 'render_clip', 'render_clips'}:
        from . import dsp
        return getattr(dsp, name)
    raise AttributeError(name)
