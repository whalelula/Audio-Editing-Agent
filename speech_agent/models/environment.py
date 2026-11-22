"""Environment shared by model workers and read-only dependency probes."""
from pathlib import Path

from speech_agent.models.registry import get_model
from speech_agent.python_environment import isolated_python_environment


def worker_environment(config, engine):
    cfg = config[engine]
    repo = Path(cfg['repo']).resolve()
    project = Path(__file__).resolve().parents[2]
    env = isolated_python_environment(
        project, *(repo/path for path in get_model(engine).installation.source_paths))
    env['HF_HUB_OFFLINE'] = '1' if cfg.get('offline', True) else '0'
    env['TRANSFORMERS_OFFLINE'] = env['HF_HUB_OFFLINE']
    if cfg.get('hf_cache'):
        env['HF_HUB_CACHE'] = str(cfg['hf_cache'])
    env.update(TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    env.setdefault('OMP_NUM_THREADS', '4')
    return env


def audio_codec_probe():
    """Exercise libsndfile and the late metadata path without model weights."""
    from io import BytesIO
    import numpy as np
    import soundfile as sf

    stream = BytesIO()
    sf.write(stream, np.zeros((64, 2), dtype='float32'), 8000,
             format='WAV', subtype='FLOAT')
    stream.seek(0)
    info = sf.info(stream)
    stream.seek(0)
    data, rate = sf.read(stream, dtype='float32', always_2d=True)
    if info.frames != 64 or rate != 8000 or data.shape != (64, 2):
        raise RuntimeError('Model environment failed FLOAT WAV encode/metadata/decode')
    return sf.__libsndfile_version__
