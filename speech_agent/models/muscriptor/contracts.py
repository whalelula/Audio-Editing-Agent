"""Lightweight excerpt and instrument contracts for the pinned official model."""
import math

SOURCE_REVISION = '7f213afecf23bd6a1b8672aa223690ee9807cefb'
MAX_SECONDS = 30
# Exact MT3_FULL_PLUS_GROUP_NAMES at SOURCE_REVISION. No fuzzy aliases.
INSTRUMENTS = (
    'acoustic_piano', 'electric_piano', 'chromatic_percussion', 'organ',
    'acoustic_guitar', 'clean_electric_guitar', 'distorted_electric_guitar',
    'acoustic_bass', 'electric_bass', 'violin', 'viola', 'cello', 'contrabass',
    'orchestral_harp', 'timpani', 'string_ensemble', 'synth_strings', 'voice',
    'orchestra_hit', 'trumpet', 'trombone', 'tuba', 'french_horn', 'brass_section',
    'soprano_and_alto_sax', 'tenor_sax', 'baritone_sax', 'oboe', 'english_horn',
    'bassoon', 'clarinet', 'flutes', 'synth_lead', 'synth_pad', 'drums',
)


def validate_request(duration, instruments=None):
    if (isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not math.isfinite(duration) or not 0 < duration <= MAX_SECONDS):
        raise ValueError('MuScriptor excerpt must contain >0 and <=30 seconds; choose a shorter region')
    if instruments is not None and (not isinstance(instruments, list) or not instruments
            or any(not isinstance(name, str) or name not in INSTRUMENTS for name in instruments)
            or len(set(instruments)) != len(instruments)):
        raise ValueError('instruments must be null or a nonempty list of distinct official names: '
                         + ', '.join(INSTRUMENTS))
    return list(instruments) if instruments is not None else None
