"""YuE2 request and Prompt Enhancer boundary validation."""
from __future__ import annotations

import math

SOURCE_REVISION = '1647252d68b70cbead046ffd3f7caf036dde47ee'
COT_MODES = ('full', 'melody', 'off')
OPERATIONS = ('generate', 'edit')
GENERATE_TASKS = frozenset({'song_generate', 'instrumental_generate', 'score_generate'})
EDIT_TASKS = frozenset({'cover_edit', 'score_edit', 'lyric_edit', 'instrumental_cover'})
# Project default; the pinned upstream default remains 1.0.
DEFAULT_SEMANTIC_TEMPERATURE = 0.1


def validate_semantic_temperature(value):
    """Resolve the project default or validate an explicit upstream override."""
    if value is None:
        return DEFAULT_SEMANTIC_TEMPERATURE
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 5):
        raise ValueError('YuE2 semantic_temperature must be finite and in [0, 5]')
    return float(value)


def validate_pe_input(instruction, *, operation='generate', style=None, lyrics=None,
                      cot=None, abc=None, instrumental=None, source_description=None,
                      cfg_scale=None, seed=831001, semantic_temperature=None):
    """Validate caller-supplied YuE2 inputs before Prompt Enhancer execution."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('YuE2 instruction must be nonempty text')
    if operation not in OPERATIONS:
        raise ValueError('YuE2 operation must be generate or edit')
    for name, value in (('style', style), ('lyrics', lyrics), ('source_description', source_description)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f'YuE2 {name} must be nonempty text when supplied')
    if instrumental is not None and not isinstance(instrumental, bool):
        raise ValueError('YuE2 instrumental must be a boolean when supplied')
    if cot is not None:
        if cot not in COT_MODES:
            raise ValueError('YuE2 cot must be full, melody or off')
        if operation == 'edit' and cot == 'off':
            raise ValueError('YuE2 editing requires cot full or melody')
        if abc is not None and cot == 'off':
            raise ValueError('YuE2 supplied ABC requires cot full or melody')
    if abc is not None and (not isinstance(abc, str) or not abc.strip()):
        raise ValueError('YuE2 abc must be nonempty text when supplied')
    if (not isinstance(seed, int) or isinstance(seed, bool)
            or not 0 <= seed < 2**63):
        raise ValueError('YuE2 seed must be an integer in [0, 2^63)')
    if cfg_scale is not None and (isinstance(cfg_scale, bool)
            or not isinstance(cfg_scale, (int, float))
            or not math.isfinite(cfg_scale) or not 0 <= cfg_scale <= 20):
        raise ValueError('YuE2 cfg_scale must be finite and in [0, 20]')
    validate_semantic_temperature(semantic_temperature)
    return {
        'instruction': instruction.strip(),
        'operation': operation,
        'style': style.strip() if style is not None else None,
        'lyrics': lyrics,
        'cot': cot,
        'abc': abc,
        'instrumental': instrumental,
        'source_description': source_description.strip() if source_description is not None else None,
        'cfg_scale': cfg_scale,
        'seed': seed,
        'semantic_temperature': validate_semantic_temperature(semantic_temperature),
    }


def validate_request(style, lyrics, *, cot='full', abc=None, cfg_scale=None, seed=831001):
    if not isinstance(style, str) or not style.strip():
        raise ValueError('YuE2 style must be nonempty text describing the target music')
    if not isinstance(lyrics, str) or not lyrics.strip():
        raise ValueError('YuE2 lyrics must be nonempty text; use [Instrumental] for instrumental music')
    if cot not in COT_MODES:
        raise ValueError('YuE2 cot must be full, melody or off')
    if abc is not None and (not isinstance(abc, str) or not abc.strip()):
        raise ValueError('YuE2 abc must be nonempty text when supplied')
    if abc is not None and cot == 'off':
        raise ValueError('YuE2 supplied ABC requires cot full or melody')
    if (not isinstance(seed, int) or isinstance(seed, bool)
            or not 0 <= seed < 2**63):
        raise ValueError('YuE2 seed must be an integer in [0, 2^63)')
    if cfg_scale is not None and (isinstance(cfg_scale, bool)
            or not isinstance(cfg_scale, (int, float))
            or not math.isfinite(cfg_scale) or not 0 <= cfg_scale <= 20):
        raise ValueError('YuE2 cfg_scale must be finite and in [0, 20]')
    return {
        'style': style.strip(), 'lyrics': lyrics, 'cot': cot, 'abc': abc,
        'cfg_scale': cfg_scale, 'seed': seed,
    }
