"""Immutable source-time MIDI evidence and matching, using hand-derived fixtures."""
import importlib
import json
from pathlib import Path
import shutil
import struct

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.execution.turns import TurnTransaction, recover_interrupted_turn
from speech_agent.perception.regions import AudioRegion


def note(pitch=60, start=1.125, end=1.625, *, instrument='piano', program=0, drum=False, id='n0'):
    return dict(note_id=id, pitch=pitch, start_seconds=start, end_seconds=end,
                instrument=instrument, program=program, is_drum=drum, end_estimated=drum)


@pytest.fixture
def project(tmp_path):
    audio = tmp_path / 'source.wav'
    sf.write(audio, np.zeros((48000, 2)), 16000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', audio)
    project.add_clip(project.original_sample_id)
    return project


def observed(project, start=1, end=2):
    sample = project.sample(project.original_sample_id)
    return AudioRegion.create(sample.file_path, {'sample_id': sample.sample_id}, start, end).observed


def register(project, notes=None, **kwargs):
    return project.add_midi(notes or [note()], observed=observed(project), model={'name': 'fixture'},
                            parameters={'source': 'fixture'}, **kwargs)


def decode_smf(path):
    """Test-only narrow decoder; absolute event ticks are independently inspected."""
    raw = Path(path).read_bytes()
    assert raw[:4] == b'MThd'
    fmt, count, division = struct.unpack('>HHH', raw[8:14])
    assert fmt == 1
    tracks = []
    offset = 14
    for _ in range(count):
        assert raw[offset:offset+4] == b'MTrk'
        size = struct.unpack('>I', raw[offset+4:offset+8])[0]
        data = raw[offset+8:offset+8+size]
        offset += 8 + size
        cursor = ticks = 0
        events = []
        while cursor < len(data):
            delta = 0
            while True:
                byte = data[cursor]; cursor += 1
                delta = (delta << 7) | (byte & 127)
                if byte < 128: break
            ticks += delta
            status = data[cursor]; cursor += 1
            if status == 255:
                kind, length = data[cursor:cursor+2]; cursor += 2
                payload = data[cursor:cursor+length]; cursor += length
                events.append((ticks, status, kind, payload))
            else:
                length = 1 if status & 240 in (192, 208) else 2
                payload = data[cursor:cursor+length]; cursor += length
                events.append((ticks, status, payload))
        tracks.append(events)
    return division, tracks


def test_register_reopen_preserves_time_and_immutable_index(project):
    original = [note()]
    result = register(project, original, cache_key='fixture-key')
    assert project.state['version'] == 6
    assert result['midi_id'] in project.state['midi_assets']
    assert 'notes' not in result
    assert not Path(result['notes_path']).is_absolute()
    original[0]['pitch'] = 10
    result['parameters']['source'] = 'changed'
    loaded = Project(project.root).midi(result['midi_id'])
    assert loaded['notes'][0] == note()
    assert loaded['parameters'] == {'source': 'fixture'}
    assert project.find_midi('fixture-key')['midi_id'] == result['midi_id']
    division, tracks = decode_smf(project.root / loaded['midi_path'])
    onsets = [ticks * .5 / division for tr in tracks for ticks, status, *rest in tr if status & 240 == 144]
    assert onsets == pytest.approx([1.125], abs=2e-5)
    assert loaded['summary']['serialization']['tempo_bpm'] == 120
    assert loaded['summary']['serialization']['velocity'] == 100
    json.dumps(loaded, allow_nan=False)


def test_many_programs_do_not_share_program_channels(project):
    notes = [note(program=i, instrument=f'g{i}', id=f'n{i}') for i in range(40)]
    result = register(project, notes)
    _, tracks = decode_smf(project.root / result['midi_path'])
    addresses = []
    for tr in tracks:
        port = next((event[3][0] for event in tr if event[1:3] == (255, 33)), 0)
        for event in tr:
            if event[1] & 240 == 192:
                addresses.append((port, event[1] & 15))
    assert len(addresses) == 40
    assert len(set(addresses)) == 40
    assert all(channel != 9 for _, channel in addresses)


@pytest.mark.parametrize('patch', [dict(start_seconds=float('nan')), dict(end_seconds=float('inf')),
    dict(start_seconds=.9), dict(end_seconds=2.1), dict(end_seconds=1.125), dict(pitch=128),
    dict(program=-1), dict(pitch=True), dict(is_drum='false'), dict(end_estimated=1)])
def test_invalid_notes_do_not_register(project, patch):
    invalid = note() | patch
    before = project.snapshot()
    with pytest.raises(ValueError):
        register(project, [invalid])
    assert project.snapshot() == before
    assert list((project.root / 'midi').iterdir()) == []


def test_failed_serialization_never_publishes_index(project, monkeypatch):
    midi = importlib.import_module('speech_agent.audio.midi')
    monkeypatch.setattr(midi, 'serialize_midi', lambda notes: (_ for _ in ()).throw(OSError('disk fixture')))
    with pytest.raises(OSError, match='disk fixture'):
        register(project)
    assert project.state['midi_assets'] == {}
    assert Project(project.root).state['midi_assets'] == {}


def test_multiple_source_and_render_analyses_remain_distinct(project):
    first = register(project, cache_key='one')
    second = register(project, [note(pitch=64)], cache_key='two')
    assert first['midi_id'] != second['midi_id']
    render = project.export()
    region = AudioRegion.create(render['path'], {'render_id': render['render_id']}, 1, 2)
    third = project.add_midi([note()], observed=region.observed, model='fixture', parameters={})
    assert project.midi(third['midi_id'])['observed']['render_id'] == render['render_id']
    assert project.midi(first['midi_id'])['notes'][0]['pitch'] == 60


@pytest.mark.parametrize('recover', [False, True])
def test_rollback_and_recovery_keep_complete_midi(project, recover):
    before = project.snapshot()['playlist']
    turn = TurnTransaction(project, 'fixture').begin()
    midi = register(project)
    project.update_clip(project.clips()[0].clip_id, gain=2)
    if recover:
        project = Project(project.root)
        recover_interrupted_turn(project)
    else:
        turn.finish({'status': 'cancelled'})
    assert project.snapshot()['playlist']['clips'] == before['clips']
    assert project.midi(midi['midi_id'])['notes'] == [note()]


def test_fork_files_work_when_parent_is_unavailable(project, tmp_path):
    from speech_agent.execution.session_store import _fork_ignore
    midi = register(project)
    child_path = tmp_path / 'child'
    shutil.copytree(project.root, child_path, ignore=_fork_ignore)
    project.root.rename(tmp_path / 'parent-unavailable')
    child = Project(child_path)
    loaded = child.midi(midi['midi_id'])
    assert loaded['notes'] == [note()]
    assert (child.root / loaded['midi_path']).read_bytes().startswith(b'MThd')


def test_drum_duration_is_explicitly_synthetic(project):
    result = register(project, [note(drum=True, end=1.9)])
    loaded = project.midi(result['midi_id'])
    assert loaded['notes'][0]['end_seconds'] == pytest.approx(1.175)
    assert loaded['notes'][0]['end_estimated'] is True
    assert any('synthetic' in warning for warning in loaded['warnings'])


def asset(notes, start=1):
    return dict(midi_id='fixture', notes=notes, observed=dict(start_seconds=start, end_seconds=start+2))


def test_queries_overlap_and_bound_pages():
    midi = importlib.import_module('speech_agent.audio.midi')
    notes = [note(start=1+i*.001, end=2, id=f'n{i}') for i in range(600)]
    result = midi.midi_query(asset(notes), start_seconds=1.5, end_seconds=1.6, limit=500)
    assert result['total'] == 600
    assert len(result['notes']) == 500
    assert result['next_offset'] == 500
    assert len(midi.midi_query(asset(notes), offset=500, limit=500)['notes']) == 100
    assert midi.midi_query(asset([note(end=1.5)]), start_seconds=1.5, end_seconds=1.6)['total'] == 0
    for kwargs in [dict(limit=501), dict(limit=True), dict(offset=-1), dict(start_seconds=float('nan')),
                   dict(start_seconds=2, end_seconds=1)]:
        with pytest.raises(ValueError): midi.midi_query(asset(notes), **kwargs)
    summary = midi.midi_summary(asset(notes))
    assert summary['note_count'] == 600
    assert 'notes' not in summary


def test_compare_uses_maximum_matching_relative_times_and_reports_instruments():
    midi = importlib.import_module('speech_agent.audio.midi')
    # c0 can match either reference; c1 only r0. Greedy matching loses a valid pair.
    candidate = asset([note(start=1.04, end=1.54, id='c0'), note(start=1, end=1.5, id='c1')])
    reference = asset([note(start=5.02, end=5.52, id='r0', program=1),
                       note(start=5.08, end=5.58, id='r1')], start=5)
    result = midi.midi_compare(candidate, reference, onset_tolerance=.05)
    assert result['matched_count'] == 2
    assert {(m['candidate_note_id'], m['reference_note_id']) for m in result['matches']} == {('c0','r1'),('c1','r0')}
    assert result['instrument_difference_count'] == 1
    assert 'status' not in result
    mismatch = midi.midi_compare(asset([note(pitch=61)]), asset([note()]))
    assert mismatch['matched_count'] == 0
    assert mismatch['unmatched_candidate_count'] == 1


def test_compare_excludes_drum_offsets_and_bounds_json():
    midi = importlib.import_module('speech_agent.audio.midi')
    drums = midi.midi_compare(asset([note(drum=True, end=1.2)]), asset([note(drum=True, end=2)]))
    assert drums['matched_count'] == 1
    assert drums['matches'][0]['offset_delta_seconds'] is None
    sustained = midi.midi_compare(asset([note(end=1.2)]), asset([note(end=2)]))
    assert sustained['matched_count'] == 0
    huge = asset([note(pitch=60, id=str(i)) for i in range(700)])
    result = midi.midi_compare(huge, asset([]))
    assert result['unmatched_candidate_count'] == 700
    assert len(result['unmatched_candidate']) == 500
    for kwargs in [dict(onset_tolerance=-1), dict(offset_tolerance=float('inf')), dict(offset_ratio=True)]:
        with pytest.raises(ValueError): midi.midi_compare(huge, huge, **kwargs)


def test_summary_accepts_unloaded_record_and_loaded_asset(project):
    midi = importlib.import_module('speech_agent.audio.midi')
    record = register(project)
    assert midi.midi_summary(record)['note_count'] == 1
    assert midi.midi_summary(record) == midi.midi_summary(project.midi(record['midi_id']))


def test_empty_analysis_is_persistent_and_has_valid_smf(project):
    midi = importlib.import_module('speech_agent.audio.midi')
    record = project.add_midi([], observed=observed(project), model='fixture', parameters={})
    loaded = Project(project.root).midi(record['midi_id'])
    assert loaded['notes'] == []
    assert loaded['summary']['note_count'] == 0
    assert midi.midi_compare(loaded,loaded)['matched_count'] == 0
    _, tracks = decode_smf(project.root / record['midi_path'])
    assert len(tracks) == 1


@pytest.mark.parametrize('change', [dict(sample_id='missing'), dict(render_id='r'),
    dict(source_duration_seconds=4), dict(start_seconds=1.00001,coverage_seconds=.99999),
    dict(coverage_seconds=.9)])
def test_observed_source_mismatch_is_not_registered(project, change):
    with pytest.raises(ValueError):
        project.add_midi([note()], observed=observed(project)|change, model='fixture', parameters={})
    assert project.state['midi_assets'] == {}


def test_duplicate_ids_and_nonfinite_provenance_are_rejected(project):
    with pytest.raises(ValueError): register(project,[note(),note()])
    with pytest.raises(ValueError):
        project.add_midi([note()], observed=observed(project), model='fixture', parameters={'bad':float('nan')})
    assert project.state['midi_assets'] == {}


def test_source_edit_keeps_old_midi_bound_to_original_audio(project):
    record = register(project)
    old_source = record['observed']['sample_id']
    project.update_clip(project.clips()[0].clip_id, gain=3, source_offset=.5)
    assert project.midi(record['midi_id'])['observed']['sample_id'] == old_source
    assert project.midi(record['midi_id'])['notes'] == [note()]


def test_drum_programs_use_separate_ports_without_melodic_collision(project):
    record = register(project,[note(id='melody'),note(id='d0',drum=True,instrument='kit0',program=0),
                               note(id='d1',drum=True,instrument='kit1',program=8)])
    _, tracks = decode_smf(project.root / record['midi_path'])
    addresses = []
    for tr in tracks:
        port = next((event[3][0] for event in tr if event[1:3] == (255,33)),0)
        addresses.extend((port,event[1]&15) for event in tr if event[1]&240 == 192)
    assert len(set(addresses)) == 3
    assert sorted(channel for _,channel in addresses) == [0,9,9]


def test_offset_ratio_uses_reference_duration_and_zero_tolerances_are_exact():
    midi = importlib.import_module('speech_agent.audio.midi')
    assert midi.midi_compare(asset([note(end=1.8)]),asset([note(end=1.7)]),offset_tolerance=0,offset_ratio=.2)['matched_count'] == 1
    assert midi.midi_compare(asset([note()]),asset([note()]),onset_tolerance=0,offset_tolerance=0,offset_ratio=0)['matched_count'] == 1
    assert midi.midi_compare(asset([note(start=1.126)]),asset([note()]),onset_tolerance=0)['matched_count'] == 0


def test_compare_separates_drum_and_pitched_namespaces_even_with_reordered_inventory():
    midi = importlib.import_module('speech_agent.audio.midi')
    piano = note(start=1.2,end=1.9,id='piano')
    drum = note(start=1.2,end=1.25,id='drum',instrument='kit',drum=True)
    separated = midi.midi_compare(asset([piano]),asset([drum]))
    assert separated['matched_count'] == 0
    assert separated['unmatched_candidate_count'] == 1
    assert separated['unmatched_reference_count'] == 1
    mixed = midi.midi_compare(asset([piano,drum]),asset([drum,piano]))
    assert mixed['matched_count'] == 2
    assert mixed['instrument_difference_count'] == 0
    assert {(pair['candidate_note_id'],pair['reference_note_id']) for pair in mixed['matches']} == {('piano','piano'),('drum','drum')}


@pytest.mark.parametrize('synthetic_end,explicit_end', [(2,2.5),(2,1.4)])
def test_unavailable_pitched_offset_matches_onset_without_numeric_offset_claim(synthetic_end,explicit_end):
    midi = importlib.import_module('speech_agent.audio.midi')
    estimated = note(start=1.2,end=synthetic_end,id='estimated') | {'end_estimated':True}
    explicit = note(start=1.2,end=explicit_end,id='explicit')
    for candidate,reference,reason in [(estimated,explicit,'candidate_end_estimated'),
                                       (explicit,estimated,'reference_end_estimated')]:
        result = midi.midi_compare(asset([candidate]),asset([reference]))
        assert result['matched_count'] == 1
        pair = result['matches'][0]
        assert pair['offset_delta_seconds'] is None
        assert pair['offset_comparison_available'] is False
        assert pair['offset_unavailable_reasons'] == [reason]
        assert pair['candidate_end_estimated'] is candidate['end_estimated']
        assert pair['reference_end_estimated'] is reference['end_estimated']
        assert result['unavailable_offset_match_count'] == 1
        assert any('synthetic or censored' in warning.lower() for warning in result['warnings'])


def test_explicit_pitched_offsets_remain_available_and_gated():
    midi = importlib.import_module('speech_agent.audio.midi')
    result = midi.midi_compare(asset([note(end=1.65)]),asset([note(end=1.625)]))
    pair = result['matches'][0]
    assert pair['offset_comparison_available'] is True
    assert pair['offset_unavailable_reasons'] == []
    assert pair['offset_delta_seconds'] == pytest.approx(.025)
    assert result['unavailable_offset_match_count'] == 0
