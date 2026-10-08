"""Immutable model-estimated notes, narrow SMF export and numerical comparison.

Source seconds are authoritative. SMF tempo and velocity are serialization
placeholders; no musical quantization, alignment, transposition or resynthesis.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import copy
import math
import struct

LIST_LIMIT = 500
DRUM_DURATION_SECONDS = .05
SERIALIZATION = dict(tempo_bpm=120, velocity=100, placeholders=True,
                     ticks_per_quarter=30000, time_resolution_seconds=1/60000,
                     time_origin='source_seconds', musical_quantization=False)
ESTIMATE_WARNING = 'Notes and instrument labels are model estimates; velocity and tempo are placeholders.'


def _number(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return float(value)


def validate_observed(observed):
    if not isinstance(observed, dict):
        raise ValueError('observed must describe exactly one audio source')
    identities = [key for key in ('sample_id', 'render_id') if observed.get(key)]
    if len(identities) != 1 or not isinstance(observed[identities[0]], str):
        raise ValueError('observed must contain exactly one sample_id or render_id')
    start = _number(observed.get('start_seconds'), 'observed start_seconds', minimum=0)
    end = _number(observed.get('end_seconds'), 'observed end_seconds', minimum=0)
    duration = _number(observed.get('source_duration_seconds'), 'source_duration_seconds', minimum=0)
    coverage = _number(observed.get('coverage_seconds'), 'coverage_seconds', minimum=0)
    if not start < end <= duration or not math.isclose(end-start, coverage, abs_tol=1e-9):
        raise ValueError('Invalid observed source interval or coverage')
    return copy.deepcopy(observed)


def canonical_notes(notes, observed):
    """Validate estimates and explicitly synthesize short percussion offsets.

    end_estimated marks synthetic fallback or boundary-censored ends; ordinary
    explicit model-predicted offsets remain False, though all notes are estimates.
    """
    if not isinstance(notes, (list, tuple)):
        raise ValueError('notes must be a sequence of note records')
    result, ids = [], set()
    first, last = observed['start_seconds'], observed['end_seconds']
    for raw in notes:
        if not isinstance(raw, dict):
            raise ValueError('Each note must be a record')
        identifier = raw.get('note_id')
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError('note_id must be nonempty and unique')
        ids.add(identifier)
        for key in ('pitch', 'program'):
            if type(raw.get(key)) is not int or not 0 <= raw[key] <= 127:
                raise ValueError(f'{key} must be an integer in 0..127')
        if not isinstance(raw.get('instrument'), str) or not raw['instrument']:
            raise ValueError('instrument must be a nonempty stable group string')
        if type(raw.get('is_drum')) is not bool or type(raw.get('end_estimated')) is not bool:
            raise ValueError('is_drum and end_estimated must be booleans')
        start = _number(raw.get('start_seconds'), 'start_seconds')
        end = _number(raw.get('end_seconds'), 'end_seconds')
        if not first <= start < end <= last:
            raise ValueError('Note must have positive duration inside the observed interval')
        drum = raw['is_drum']
        result.append(dict(note_id=identifier, pitch=raw['pitch'], start_seconds=start,
                           end_seconds=min(start+DRUM_DURATION_SECONDS, last) if drum else end,
                           instrument=raw['instrument'], program=raw['program'], is_drum=drum,
                           end_estimated=True if drum else raw['end_estimated']))
    return sorted(result, key=lambda note: (note['start_seconds'], note['pitch'], note['note_id']))


def _vlq(value):
    if not 0 <= value <= 0xfffffff:
        raise ValueError('SMF event interval exceeds its 28-bit delta-time range')
    result = [value & 127]
    value >>= 7
    while value:
        result.append((value & 127) | 128)
        value >>= 7
    return bytes(reversed(result))


def _meta(kind, value):
    return bytes((255, kind)) + _vlq(len(value)) + value


def _track(events):
    payload, previous = bytearray(), 0
    for tick, priority, data in sorted(events, key=lambda event: (event[0], event[1])):
        payload.extend(_vlq(tick-previous)); payload.extend(data); previous = tick
    payload.extend(b'\x00\xff\x2f\x00')
    return b'MTrk' + struct.pack('>I', len(payload)) + payload


def serialize_midi(notes):
    """Return type-1 SMF bytes without importing/reading external MIDI files."""
    groups = defaultdict(list)
    for note in notes:
        groups[(note['instrument'], note['program'], note['is_drum'])].append(note)
    tracks = [_track([(0, 0, _meta(81, b'\x07\xa1\x20')),
                      (0, 1, _meta(1, b'Model estimates; 120 BPM and velocity100 are placeholders; source seconds.'))])]
    melodic = percussion = 0
    for (instrument, program, drum), group in sorted(groups.items()):
        if drum:
            port, channel = percussion, 9
            percussion += 1
        else:
            port, slot = divmod(melodic, 15)
            channel = slot if slot < 9 else slot + 1
            melodic += 1
        if port >= 128:
            raise ValueError('Instrument groups exceed the SMF MIDI-port address space')
        events = [(0, 0, _meta(33, bytes((port,)))),
                  (0, 1, _meta(3, instrument.encode('utf-8'))),
                  (0, 2, bytes((192 | channel, program)))]
        for note in group:
            start = round(note['start_seconds'] * 60000)
            end = max(start+1, round(note['end_seconds'] * 60000))
            events.extend([(start, 4, bytes((144 | channel, note['pitch'], 100))),
                           (end, 3, bytes((128 | channel, note['pitch'], 0)))])
        tracks.append(_track(events))
    if len(tracks) > 65535:
        raise ValueError('Too many SMF tracks')
    return b'MThd' + struct.pack('>IHHH', 6, 1, len(tracks), 30000) + b''.join(tracks)


def midi_summary(asset):
    if 'notes' not in asset and 'summary' in asset:
        return copy.deepcopy(asset['summary'])
    notes = asset.get('notes', [])
    groups = Counter((n['instrument'], n['program'], n['is_drum']) for n in notes)
    instruments = [dict(instrument=key[0], program=key[1], is_drum=key[2], note_count=count)
                   for key, count in sorted(groups.items())]
    return dict(note_count=len(notes), drum_note_count=sum(n['is_drum'] for n in notes),
                estimated_end_count=sum(n['end_estimated'] for n in notes),
                first_start_seconds=min((n['start_seconds'] for n in notes), default=None),
                last_end_seconds=max((n['end_seconds'] for n in notes), default=None),
                pitch_min=min((n['pitch'] for n in notes), default=None),
                pitch_max=max((n['pitch'] for n in notes), default=None),
                instrument_group_count=len(instruments), instruments=instruments[:LIST_LIMIT],
                instruments_truncated=len(instruments)>LIST_LIMIT,
                serialization=copy.deepcopy(SERIALIZATION), estimates=True)


def midi_query(asset, start_seconds=None, end_seconds=None, offset=0, limit=100):
    for key, value in (('offset', offset), ('limit', limit)):
        if type(value) is not int or value < (1 if key == 'limit' else 0):
            raise ValueError(f'{key} must be a valid integer')
    if limit > LIST_LIMIT:
        raise ValueError('limit must be at most 500')
    start = asset['observed']['start_seconds'] if start_seconds is None else _number(start_seconds, 'start_seconds', minimum=0)
    end = asset['observed']['end_seconds'] if end_seconds is None else _number(end_seconds, 'end_seconds', minimum=0)
    if not start < end:
        raise ValueError('Query must have start_seconds < end_seconds')
    selected = sorted((n for n in asset['notes'] if n['start_seconds'] < end and n['end_seconds'] > start),
                      key=lambda n: (n['start_seconds'], n['pitch'], n['note_id']))
    page = copy.deepcopy(selected[offset:offset+limit])
    return dict(midi_id=asset.get('midi_id'), observed=copy.deepcopy(asset['observed']), estimates=True,
                start_seconds=start, end_seconds=end, total=len(selected), offset=offset, limit=limit,
                next_offset=offset+len(page) if offset+len(page)<len(selected) else None, notes=page)


def midi_compare(candidate, reference, onset_tolerance=.05, offset_tolerance=.05, offset_ratio=.2):
    """Maximum-cardinality pitch/time match; no inferred alignment or verdict."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    onset = _number(onset_tolerance, 'onset_tolerance', minimum=0)
    offset = _number(offset_tolerance, 'offset_tolerance', minimum=0)
    ratio = _number(offset_ratio, 'offset_ratio', minimum=0)
    cnotes, rnotes = candidate['notes'], reference['notes']
    cstart, rstart = candidate['observed']['start_seconds'], reference['observed']['start_seconds']
    by_pitch = defaultdict(list)
    for index, note in enumerate(rnotes):
        by_pitch[(note['is_drum'], note['pitch'])].append((note['start_seconds']-rstart, index))
    for entries in by_pitch.values(): entries.sort()
    rows, columns = [], []
    for ci, cn in enumerate(cnotes):
        relative = cn['start_seconds']-cstart
        entries = by_pitch[(cn['is_drum'], cn['pitch'])]
        left = bisect_left(entries, (relative-onset-1e-12, -1))
        right = bisect_right(entries, (relative+onset+1e-12, len(rnotes)))
        for _, ri in entries[left:right]:
            rn = rnotes[ri]
            duration = rn['end_seconds']-rn['start_seconds']
            delta = abs((cn['end_seconds']-cstart)-(rn['end_seconds']-rstart))
            unavailable = cn['is_drum'] or cn['end_estimated'] or rn['end_estimated']
            if unavailable or delta <= max(offset, ratio*duration)+1e-12:
                rows.append(ci); columns.append(ri)
    if cnotes and rnotes:
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, columns)), shape=(len(cnotes), len(rnotes)))
        matching = maximum_bipartite_matching(graph, perm_type='column').tolist()
    else:
        matching = [-1] * len(cnotes)
    matches, differences, used = [], [], set()
    for ci, ri in enumerate(matching):
        if ri < 0: continue
        cn, rn = cnotes[ci], rnotes[ri]
        used.add(ri)
        unavailable_reasons = []
        if cn['is_drum']:
            unavailable_reasons.append('drum_duration_synthetic')
        if cn['end_estimated']:
            unavailable_reasons.append('candidate_end_estimated')
        if rn['end_estimated']:
            unavailable_reasons.append('reference_end_estimated')
        pair = dict(candidate_note_id=cn['note_id'], reference_note_id=rn['note_id'], pitch=cn['pitch'],
                    is_drum=cn['is_drum'],
                    onset_delta_seconds=(cn['start_seconds']-cstart)-(rn['start_seconds']-rstart),
                    candidate_end_estimated=cn['end_estimated'], reference_end_estimated=rn['end_estimated'],
                    offset_comparison_available=not unavailable_reasons,
                    offset_unavailable_reasons=unavailable_reasons,
                    offset_delta_seconds=None if unavailable_reasons else
                    (cn['end_seconds']-cstart)-(rn['end_seconds']-rstart))
        matches.append(pair)
        keys = ('instrument', 'program', 'is_drum')
        if any(cn[k] != rn[k] for k in keys):
            differences.append(dict(candidate_note_id=cn['note_id'], reference_note_id=rn['note_id'],
                                    candidate={k: cn[k] for k in keys}, reference={k: rn[k] for k in keys}))
    unmatched_c = [n['note_id'] for i, n in enumerate(cnotes) if matching[i]<0]
    unmatched_r = [n['note_id'] for i, n in enumerate(rnotes) if i not in used]
    return dict(estimates=True, alignment='each_observed_start; no inferred alignment',
                candidate_observed=copy.deepcopy(candidate['observed']), reference_observed=copy.deepcopy(reference['observed']),
                parameters=dict(onset_tolerance=onset, offset_tolerance=offset, offset_ratio=ratio,
                                offset_ratio_duration='reference', drum_offsets_excluded=True,
                                estimated_offsets_excluded=True, matching_partition=['is_drum', 'pitch']),
                candidate_note_count=len(cnotes), reference_note_count=len(rnotes), matched_count=len(matches),
                matches=matches[:LIST_LIMIT], unmatched_candidate_count=len(unmatched_c),
                unavailable_offset_match_count=sum(not pair['offset_comparison_available'] for pair in matches),
                unmatched_reference_count=len(unmatched_r), unmatched_candidate=unmatched_c[:LIST_LIMIT],
                unmatched_reference=unmatched_r[:LIST_LIMIT], instrument_difference_count=len(differences),
                instrument_differences=differences[:LIST_LIMIT], list_limit=LIST_LIMIT,
                lists_truncated=any(len(seq)>LIST_LIMIT for seq in (matches, unmatched_c, unmatched_r, differences)),
                warnings=[ESTIMATE_WARNING, 'Matching reports estimates; no automatic time stretch or transposition.',
                          'Drum durations and synthetic or censored pitched offsets are unavailable for offset gating and numeric offset differences.'])
