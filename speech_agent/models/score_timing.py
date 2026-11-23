"""Small, model-free timing summaries for the native SheetSage2/YuE2 ABC dialect.

Padding comes from the pinned exporter's diagnostics, never from guessing that
rests at the edges were inserted. Unknown notation/diagnostics stay unknown.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
import re
from pathlib import Path


def abc_timing(abc: str) -> dict:
    """Count sequential measures per voice, including Z<n>, without double counting."""
    meters, tempos, counts = [], [], {}
    voice, pending, in_body = 'default', False, False
    supported = True
    unit, current_meter = None, None
    # Timing only: pitches/chords/keys are deliberately not interpreted.
    token = re.compile(r'(?:\^{1,2}|_{1,2}|=)?[A-Ga-g][,\x27]*\d*(?:/\d*)?|z\d*(?:/\d*)?|Z\d*|-|\s+')
    for raw in abc.splitlines():
        line = raw.split('%', 1)[0].strip()
        if not line:
            continue
        field = re.fullmatch(r'([A-Za-z]):\s*(.*)', line)
        if field:
            name, value = field.groups()
            if name == 'M':
                if re.fullmatch(r'[1-9]\d*/[1-9]\d*', value):
                    if value not in meters: meters.append(value)
                    current_meter = Fraction(value)
                else:
                    supported = False
            elif name == 'Q':
                match = re.fullmatch(r'([1-9]\d*/[1-9]\d*)\s*=\s*(\d+(?:\.\d+)?)', value)
                if match and Fraction(match[1]) > 0 and 0 < float(match[2]) < math.inf:
                    tempo = dict(beat_unit=match[1], bpm=float(match[2]),
                                 quarter_bpm=float(Fraction(match[1])*4)*float(match[2]))
                    if tempo not in tempos: tempos.append(tempo)
                else:
                    supported = False
            elif name == 'V':
                if pending: supported = False
                voice = value.split()[0] if value.split() else 'unknown'
                if voice == 'unknown': supported = False
                pending = False
            elif name == 'L':
                if re.fullmatch(r'[1-9]\d*/[1-9]\d*', value):
                    unit = Fraction(value)
                else:
                    supported = False
            elif name == 'K':
                in_body = True
            elif name not in {'X', 'T', 'L', 'C', 'S', 'O', 'N'}:
                supported = False
            continue
        if not in_body:
            continue
        line = re.sub(r'"[^"\n]*"', '', line)
        line = re.sub(r'\[K:[^\]]+\]', '', line)
        if any(char in line for char in ':[](){}<>!+'):
            supported = False
        # A compressed full-measure rest may represent several bars behind one |.
        for segment in line.split('|')[:-1]:
            segment = segment.strip()
            if not segment:
                if pending:
                    counts[voice] = counts.get(voice, 0)+1
                    pending = False
                continue
            if pending: supported = False
            rest = re.fullmatch(r'Z(\d*)', segment)
            count = int(rest[1] or 1) if rest else 1
            if count < 1 or token.sub('', segment): supported = False
            if not rest:
                note_lengths = re.findall(r'(?:\^{1,2}|_{1,2}|=)?[A-Ga-gz][,\x27]*(\d*(?:/\d*)?)', segment)
                duration = Fraction(0)
                for length in note_lengths:
                    if '/' in length:
                        numerator, denominator = length.split('/')
                        divisor = int(denominator or 2)
                        multiplier = Fraction(int(numerator or 1), divisor) if divisor > 0 else Fraction(0)
                    else:
                        multiplier = Fraction(int(length or 1))
                    if multiplier <= 0: supported = False
                    duration += multiplier*(unit or 0)
                if 'Z' in segment or unit is None or duration != current_meter:
                    supported = False
            counts[voice] = counts.get(voice, 0)+count
            pending = False
        last = line.rsplit('|', 1)[-1].strip()
        if last:
            # Native exporter always terminates each measure. Do not guess
            # the duration of a pickup or an unterminated trailing measure.
            pending = True
            if token.sub('', last): supported = False
    if pending: supported = False
    values = set(counts.values())
    measure_count = next(iter(values)) if supported and len(values) == 1 else None
    meter = meters[0] if len(meters) == 1 else None
    tempo = tempos[0] if len(tempos) == 1 else None
    seconds_per_bar = (float(Fraction(meter))*4*60/tempo['quarter_bpm']
                       if meter and tempo else None)
    return dict(meter=meter, meters=meters, tempo=tempo, tempos=tempos,
                measure_count=measure_count, voice_measure_counts=counts,
                whole_note_seconds=240/tempo['quarter_bpm'] if tempo else None,
                seconds_per_bar=seconds_per_bar,
                constant_meter_and_tempo=bool(supported and meter and tempo),
                nominal_duration_seconds=measure_count*seconds_per_bar
                if measure_count is not None and seconds_per_bar is not None else None,
                timing_supported=supported)


_PADDING = re.compile(
    r'measure (\d+): padded (leading|final) (\d+)/(\d+) span '
    r'to (?:declared )?(\d+)/(\d+) with (preceding|trailing) rest')


def transcription_timing(abc: str, result: dict, *, source_duration: float,
                         artifact_dir: str | Path | None = None) -> dict:
    """Retain source/coverage separately and decode actual exporter decisions."""
    raw = dict(result)
    directory = Path(artifact_dir) if artifact_dir else None
    if directory and (directory/'result.json').is_file():
        saved = json.loads((directory/'result.json').read_text(encoding='utf-8'))
        raw = {**saved, **raw}
    score = abc_timing(abc)
    diagnostics = raw.get('diagnostics')
    known = isinstance(diagnostics, list) and all(isinstance(x, str) for x in diagnostics)
    diagnostics = diagnostics if known else []
    count = raw.get('abc_measures', score['measure_count'])
    first = dict(status='none' if known else 'unknown', padded=False if known else None,
                 measure_index=0)
    last = dict(status='none' if known else 'unknown', padded=False if known else None,
                measure_index=count-1 if isinstance(count, int) and count > 0 else None)
    for message in diagnostics:
        match = _PADDING.fullmatch(message)
        if not match:
            if 'padded' in message and ('leading' in message or 'final' in message):
                side = first if 'leading' in message else last
                side.update(status='unknown', padded=None, diagnostic=message)
            continue
        index, direction, observed_n, observed_d, notated_n, notated_d, rest = match.groups()
        side = first if direction == 'leading' else last
        if int(observed_d) < 1 or int(notated_d) < 1:
            side.update(status='unknown', padded=None, diagnostic=message)
            continue
        added = Fraction(int(notated_n), int(notated_d))-Fraction(int(observed_n), int(observed_d))
        expected = 0 if direction == 'leading' else last['measure_index']
        if (added <= 0
                or int(index) != expected or rest != ('preceding' if direction == 'leading' else 'trailing')):
            side.update(status='unknown', padded=None, diagnostic=message)
            continue
        side.update(status='padded', padded=True, measure_index=int(index),
                    observed_span=f'{observed_n}/{observed_d}',
                    notated_span=f'{notated_n}/{notated_d}',
                    added_whole_notes=str(added), added_quarter_notes=float(added*4),
                    nominal_seconds=float(added*4)*60/score['tempo']['quarter_bpm']
                    if score['constant_meter_and_tempo'] else None,
                    diagnostic=message)
    # A normal edge has zero added duration; unknown is never silently zero.
    for side in (first, last):
        if side['padded'] is False:
            side.update(added_whole_notes='0', added_quarter_notes=0., nominal_seconds=0.)
    timing = dict(source_duration_seconds=source_duration,
                  coverage_seconds=raw.get('duration_seconds'), score=score,
                  first_measure_padding=first, last_measure_padding=last,
                  diagnostics=diagnostics, diagnostics_available=known)
    # The exporter's beat grid can extend past EOF to the next beat. This is
    # quantization coverage, distinct from the explicitly added edge rests.
    if directory and (directory/'notation/song_beats.txt').is_file():
        rows = (directory/'notation/song_beats.txt').read_text(encoding='utf-8').splitlines()
        times = [float(row.split()[0]) for row in rows if row.strip()]
        if times:
            timing['notation_source_start_seconds'] = times[0]
            timing['notation_source_end_seconds'] = times[-1]
    return timing


def compare_score_timing(source_score: dict | None, input_score: dict | None) -> dict:
    """Compare musical tempo (not Q spelling), literal meter and sequential bar count."""
    changed, unknown = [], []
    for field in ('tempo', 'meter', 'measure_count'):
        source = (source_score or {}).get(field)
        supplied = (input_score or {}).get(field)
        if source is None or supplied is None:
            unknown.append(field)
            continue
        if field == 'tempo':
            source = Fraction(source['beat_unit'])*4*Fraction(str(source['bpm']))
            supplied = Fraction(supplied['beat_unit'])*4*Fraction(str(supplied['bpm']))
        if source != supplied:
            changed.append(field)
    return dict(status='changed' if changed else ('unknown' if unknown else 'same'),
                changed_fields=changed, unknown_fields=unknown)


def _input_padding(padding: dict, input_score: dict | None) -> dict:
    """Map the preserved edge-padding fraction onto the actual input measure/tempo.

    The source diagnostics identify the inserted fraction, not generation seconds.
    Explicit edits to the padding rests themselves require symbolic inspection by
    the agent; the mapping assumption is disclosed instead of treated as measured.
    """
    result = dict(padded=padding.get('padded'), added_whole_notes=None,
                  added_quarter_notes=None, nominal_seconds=None,
                  calculation_basis='input_abc',
                  mapping_assumption='preserved_edge_padding_fraction')
    if padding.get('padded') is False:
        result.update(added_whole_notes='0', added_quarter_notes=0., nominal_seconds=0.)
    elif padding.get('padded') is True and (input_score or {}).get('constant_meter_and_tempo'):
        notated = padding.get('notated_span')
        observed = padding.get('observed_span')
        if notated and observed:
            fraction = (Fraction(notated)-Fraction(observed))/Fraction(notated)
            added = fraction*Fraction(input_score['meter'])
            result.update(padding_fraction_of_measure=str(fraction),
                          added_whole_notes=str(added), added_quarter_notes=float(added*4),
                          nominal_seconds=float(added)*input_score['whole_note_seconds'])
    return result


def generation_timing(abc: str | None, output_duration: float, transcription: dict | None,
                      *, output_abc: str | None = None) -> dict:
    """Bundle provenance and conditions, without presenting a score as audio alignment."""
    timing = transcription.get('timing', {}) if transcription else {}
    first = timing.get('first_measure_padding', dict(status='unknown', padded=None))
    last = timing.get('last_measure_padding', dict(status='unknown', padded=None))
    source_abc = transcription.get('abc') if transcription else None
    source_score = abc_timing(source_abc) if source_abc else timing.get('score')
    input_score = abc_timing(abc) if abc else None
    input_first, input_last = _input_padding(first, input_score), _input_padding(last, input_score)
    states = [first.get('padded'), last.get('padded')]
    required = True if True in states else (False if states == [False, False] else None)
    return dict(transcription_id=transcription['observation_id'] if transcription else None,
                source_sample_id=transcription['sample_id'] if transcription else None,
                source_duration_seconds=timing.get('source_duration_seconds'),
                transcription_coverage_seconds=timing.get('coverage_seconds'),
                output_duration_seconds=output_duration,
                first_measure_padding=first, last_measure_padding=last,
                transcription_abc=source_abc, input_abc=abc,
                source_score=source_score, generation_score=input_score,
                output_score=abc_timing(output_abc) if output_abc else None,
                timing_comparison=compare_score_timing(source_score, input_score),
                crop_timing=dict(calculation_basis='input_abc',
                                 first_measure_padding=input_first, last_measure_padding=input_last,
                                 head_seconds=input_first['nominal_seconds'],
                                 tail_seconds=input_last['nominal_seconds']),
                notation_source_start_seconds=timing.get('notation_source_start_seconds'),
                notation_source_end_seconds=timing.get('notation_source_end_seconds'),
                post_processing_required=required,
                )


def strip_abc_chords(abc: str) -> str:
    """Remove quoted chord symbols from native ABC music lines while keeping headers/comments."""
    out = []
    in_body = False
    for raw in abc.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith('%'):
            out.append(raw)
            continue
        if not in_body:
            out.append(raw)
            if stripped.startswith('K:'):
                in_body = True
            continue
        if re.match(r'^[A-Za-z]:', stripped):
            out.append(raw)
            continue
        out.append(re.sub(r'"[^"\n]*"', '', raw))
    return '\n'.join(out) + ('\n' if abc.endswith('\n') else '')


def abc_summary(abc: str) -> dict:
    """Compact read-only summary of native ABC metadata and structure for PE context."""
    timing = abc_timing(abc)
    keys, voices, sections = [], [], []
    for raw in abc.splitlines():
        line = raw.strip()
        if line.startswith('K:') and not line[2:].strip() in keys:
            val = line[2:].strip()
            if val:
                keys.append(val)
        elif line.startswith('V:'):
            name = line[2:].split()[0] if line[2:].split() else ''
            if name and name not in voices:
                voices.append(name)
        elif line.startswith('%') and not line.startswith('%%'):
            tag = line[1:].strip()
            if tag:
                sections.append(tag)
    return {
        'meter': timing['meter'],
        'tempo_quarter_bpm': timing['tempo']['quarter_bpm'] if timing['tempo'] else None,
        'keys': keys,
        'voices': voices,
        'measure_count': timing['measure_count'],
        'nominal_duration_seconds': timing['nominal_duration_seconds'],
        'sections': sections[:24],
        'has_chords': bool(re.search(r'"[^"\n]*"', abc.split('K:', 1)[-1])) if 'K:' in abc else False,
    }
