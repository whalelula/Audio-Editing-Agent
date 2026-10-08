"""Strict bounded excerpt and factual-question contracts."""
import math
from pathlib import Path

SOURCE_REVISION = 'c28a945853c7fee357f55d976b8abce51874bd94'
MOSS_REVISION = 'ad107c7ddaa06de168a0dfbc18d3e1e6a40c0e5e'
WEIGHT_REVISION = 'fce7f8304e96cc2d3398b8106456cbb2ecec3139'
MAX_QUESTION_CHARS = 4096


def validate_question(question):
    if (not isinstance(question, str) or not question.strip()
            or len(question) > MAX_QUESTION_CHARS):
        raise ValueError('question must contain 1..4096 characters of nonempty text')
    return question.strip()


def audio_inputs(source_path, reference_path=None, *, check_samples=False):
    import soundfile as sf
    inputs = []
    for label, value in [('A', source_path), ('B', reference_path)]:
        if label == 'B' and value is None:
            continue
        if not isinstance(value, (str, Path)):
            raise ValueError('Source audio path is required')
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        info = sf.info(path)
        # Compare frames before division: an extra frame must never round to 30s.
        if info.samplerate <= 0 or not 0 < info.frames <= 30*info.samplerate:
            raise ValueError('Each MOSS audio excerpt must contain >0 and <=30 seconds')
        if not 1 <= info.channels <= 32:
            raise ValueError('MOSS audio must contain 1..32 channels')
        if check_samples:
            import numpy as np
            with sf.SoundFile(path) as stream:
                for block in stream.blocks(blocksize=65536, dtype='float32', always_2d=True):
                    if not np.isfinite(block).all():
                        raise ValueError('MOSS audio samples must be finite')
        inputs.append(dict(label=label, path=str(path), frames=info.frames,
            sample_rate=info.samplerate, channels=info.channels,
            coverage_seconds=info.frames/info.samplerate, time_origin='excerpt_seconds'))
    return inputs


def factual_prompt(question, paired):
    role = ('The first audio is A and the second is B. Describe each independently '
            'before comparing them. ' if paired else 'The audio is A. ')
    return (role + 'Report only audible observations about instruments, vocals, rhythm '
            'and changes relevant to the question. State uncertainty; detailed counts '
            'and tempo are estimates. Do not judge task success.\nQuestion: ' + question)
