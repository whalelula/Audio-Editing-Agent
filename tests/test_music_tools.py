"""Project Python and persisted music evidence from earlier runs."""
import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.dsh.task_context import task_facts
from speech_agent.execution import TurnContext
from speech_agent.execution.session_store import SessionStore
from speech_agent.execution.tools import ToolExecutor
from speech_agent.execution.turns import TurnTransaction
from test_music_midi import note
from test_service import Engines, Perception


@pytest.fixture
def music(tmp_path):
    path = tmp_path / 'audio.wav'
    sf.write(path, np.zeros(5 * 8000), 8000, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', path)
    project.add_clip(project.original_sample_id)
    executor = ToolExecutor(
        project, {'limits': {'python_timeout_seconds': 30}}, engines=Engines(),
        perception=Perception(), context=TurnContext.create(project.root, 'Inspect music'),
    )
    yield executor
    executor.close()


def store_music_transcription(project, context, observed, observation_id):
    midi = project.add_midi([note()], observed=observed, model={'name': 'fixture'}, parameters={})
    record = {
        'observation_id': observation_id, 'kind': 'music_transcription', 'midi_id': midi['midi_id'],
        'summary': midi['summary'], 'observed': observed, 'coverage_seconds': observed['coverage_seconds'],
        'completion_status': 'complete',
    }
    context.record_observation(record)
    return record


@pytest.fixture
def historic_transcription(music):
    observed = music.audio_sources.region(sample_id=music.project.original_sample_id,
                                          start_seconds=1, end_seconds=2).observed
    return store_music_transcription(music.project, music.context, observed, 'historical-transcription')


def test_historical_midi_appears_in_task_facts_without_notes(music, historic_transcription):
    project = Project(music.project.root)
    context = TurnContext.create(project.root, 'Inspect saved evidence')
    facts = json.loads(task_facts(project, context))
    midi, = facts['midi_assets']
    assert midi['midi_id'] == historic_transcription['midi_id']
    assert midi['observed']['start_seconds'] == 1 and midi['observed']['end_seconds'] == 2
    assert 'notes' not in midi
    assert facts['available_observations'] == [historic_transcription]
    assert project.midi(midi['midi_id'])['notes'] == [note()]


def test_python_can_analyze_a_selected_audio_region(music):
    source = music.project.original_sample_id
    result = music.call('run_python', {'code': f"""
from speech_agent.perception.features import envelope, transients
sample = project.sample({source!r})
rate = sample.sample_rate
section = sample.data[3 * rate:4 * rate]
env = envelope(section, rate, candidate_times=[.2])
attacks = transients(section, rate)
result = {{
    'range_seconds': [3, 4],
    'candidate': 3 + env['candidate_measurements'][0]['candidate_time_seconds'],
    'energy_candidates': attacks['energy_candidates_total']
}}
"""})['result']
    assert result == {'range_seconds': [3, 4], 'candidate': 3.2, 'energy_candidates': 0}
    assert music.context.state['engine_attempts'] == {}


def test_compact_dsp_findings_survive_context_and_reopen(music, tmp_path):
    rate = 8000
    time = np.arange(rate)/rate
    signal = np.zeros(rate)
    first = (time >= .1) & (time < .4)
    second = time >= .5
    signal[first] = np.sin(2*np.pi*440*time[first])*np.exp(-40*(time[first]-.1))
    signal[second] = .5*np.sin(2*np.pi*440*time[second])
    path = tmp_path/'ring-and-sustain.wav'
    sf.write(path, signal, rate, subtype='FLOAT')
    asset = music.project.import_asset(path)
    from speech_agent.perception import features
    region = music.audio_sources.region(sample_id=asset.sample_id)
    data = asset.data.reshape(-1, 1)
    transient = features.transients(data, rate) | {
        'kind': 'transients', 'observation_id': 'historic-transients', 'observed': region.observed}
    envelope = features.envelope(data, rate, candidate_times=[.1, .5]) | {
        'kind': 'envelope', 'observation_id': 'historic-envelope', 'observed': region.observed}
    for record in (transient, envelope):
        music.context.record_observation(record)
    assert transient['energy_candidates_total'] > 0 and transient['spectral_candidates_total'] > 0
    assert envelope['peaks_total'] > 0
    assert envelope['candidate_measurements'][0]['decay_censored'] is False
    assert envelope['candidate_measurements'][1]['decay_censored'] is True
    evidence_ids = [transient['observation_id'], envelope['observation_id']]
    reopened = TurnContext.load(music.context.directory)
    facts = json.loads(task_facts(Project(music.project.root), reopened))
    for compact in (facts['available_observations'],):
        by_id = {record['observation_id']: record for record in compact}
        a, b = by_id[evidence_ids[0]], by_id[evidence_ids[1]]
        assert a['energy_candidates_total'] == transient['energy_candidates_total']
        assert a['spectral_candidates_total'] == transient['spectral_candidates_total']
        assert a['lists_truncated'] is False
        assert b['candidate_measurements_total'] == 2 and b['peaks_total'] == envelope['peaks_total']
        assert b['candidate_measurements'] == envelope['candidate_measurements']
        assert b['candidate_measurements_truncated'] is False
        assert b['curve_step_seconds'] == .005
        assert 'rms_curve' not in b and 'peaks' not in b


def test_compact_envelope_discloses_bounded_measurement_sample(music):
    from speech_agent.perception import features
    envelope = features.envelope(np.zeros((8000, 1)), 8000, candidate_times=[i*.05 for i in range(12)]) | {
        'kind': 'envelope', 'observation_id': 'historic-envelope'}
    from speech_agent.execution.evidence import concise_observation
    compact = concise_observation(envelope)
    assert compact['candidate_measurements_total'] == 12
    assert len(compact['candidate_measurements']) == 8
    assert compact['candidate_measurements_truncated'] is True
    assert compact['lists_truncated'] is False
    assert all(row['decay_censored'] and row['censor_reason'] == 'no_positive_peak'
               for row in compact['candidate_measurements'])


def test_recent_observations_follow_persisted_chronology_after_reopen(music):
    # Creation order, IDs, timestamps and last save times deliberately disagree.
    order = list(range(0, 35, 2)) + list(range(1, 35, 2))
    for i in order:
        context = TurnContext.create(music.project.root, 'Historical', turn_id=f'turn_{34-i:02d}')
        context.update(created_at=100+i, started_at=1000-i)
        for suffix in ('a', 'b'):
            context.record_observation({'observation_id': f'obs_{i}_{suffix}', 'kind': 'listening', 'answer': str(i)})
    older = TurnContext.load(music.project.root/'turns'/'turn_34')
    older.update(instruction='Later save must not reorder this old turn')
    current = TurnContext.create(music.project.root, 'Current', turn_id='turn_current')
    current.update(created_at=0)
    current.record_observation({'observation_id': 'obs_current', 'kind': 'listening', 'answer': 'Current'})
    reopened = TurnContext.load(current.directory)
    facts = json.loads(task_facts(music.project, reopened))['available_observations']
    expected = ['obs_20_b'] + [f'obs_{i}_{suffix}' for i in range(21, 35) for suffix in ('a', 'b')] + ['obs_current']
    assert [record['observation_id'] for record in facts] == expected


def test_active_duplicate_observation_is_authoritative_and_newest(music):
    prior = TurnContext.create(music.project.root, 'Prior', turn_id='turn_z')
    prior.update(created_at=10)
    prior.record_observation({'observation_id': 'shared', 'kind': 'listening', 'answer': 'Old'})
    prior.record_observation({'observation_id': 'prior-second', 'kind': 'listening', 'answer': 'Second'})
    current = TurnContext.create(music.project.root, 'Current', turn_id='turn_a')
    current.record_observation({'observation_id': 'current-first', 'kind': 'listening', 'answer': 'First'})
    current.record_observation({'observation_id': 'shared', 'kind': 'listening', 'answer': 'Saved current'})
    current = TurnContext.load(current.directory)
    current.state['observations'][-1]['answer'] = 'Unsaved authoritative current'
    available = current.available_observations()
    assert [record['observation_id'] for record in available] == ['prior-second', 'current-first', 'shared']
    assert available[-1]['answer'] == 'Unsaved authoritative current'


def test_history_without_creation_timestamp_uses_persisted_start_time(music):
    for identity, timestamp in [('turn_a', 300), ('turn_z', 100)]:
        context = TurnContext.create(music.project.root, 'Prior', turn_id=identity)
        context.state.pop('created_at', None)
        context.update(started_at=timestamp)
        context.record_observation({'observation_id': identity, 'kind': 'listening', 'answer': identity})
    assert [record['observation_id'] for record in music.context.available_observations()] == ['turn_z', 'turn_a']


def test_earlier_contexts_use_durable_event_times_instead_of_last_save(music, monkeypatch):
    import speech_agent.execution.context as context_module
    for identity, timestamp in [('turn_a', 300), ('turn_z', 100)]:
        context = TurnContext.create(music.project.root, 'Earlier pending context', turn_id=identity)
        context.state.pop('created_at', None)
        with monkeypatch.context() as patch:
            patch.setattr(context_module.time, 'time', lambda: timestamp)
            context.record_observation({'observation_id': identity, 'kind': 'listening', 'answer': identity})
    older = TurnContext.load(music.project.root/'turns'/'turn_z')
    older.update(instruction='A later save does not make this turn newest')
    reopened = TurnContext.load(music.context.directory)
    assert [record['observation_id'] for record in reopened.available_observations()] == ['turn_z', 'turn_a']


def test_undated_history_stays_older_than_dated_evidence(music):
    undated = TurnContext.create(music.project.root, 'Undated', turn_id='turn_z')
    undated.state.pop('created_at', None)
    undated.update(observations=[{'observation_id': 'undated', 'kind': 'listening', 'answer': 'Old'}])
    dated = TurnContext.create(music.project.root, 'Dated', turn_id='turn_a')
    dated.update(created_at=100)
    dated.record_observation({'observation_id': 'dated', 'kind': 'listening', 'answer': 'New'})
    assert [record['observation_id'] for record in music.context.available_observations()] == ['undated', 'dated']


def test_python_can_compare_historical_midi(music, historic_transcription):
    result = music.call('run_python', {'code': f"""
from speech_agent.audio.midi import midi_summary, midi_query, midi_compare
notes = project.midi({historic_transcription['midi_id']!r})
result = [midi_summary(notes)['note_count'],
          midi_query(notes, start_seconds=1.2, end_seconds=1.4)['total'],
          midi_compare(notes, notes)['matched_count']]
"""})['result']
    assert result == [1, 1, 1]
    assert music.context.state['engine_attempts'] == {}


def test_complete_evidence_survives_cancel_reopen_and_session_fork(music, tmp_path):
    store = SessionStore(tmp_path / 'sessions')
    parent, child = store.allocate(), store.allocate()
    parent_project = store.path(parent) / 'project'
    shutil.copytree(music.project.root, parent_project)
    project = Project(parent_project)
    turn = TurnTransaction(project, 'Update a project containing music evidence').begin()
    observed = music.audio_sources.region(sample_id=music.project.original_sample_id,
                                          start_seconds=1, end_seconds=2).observed
    stored = store_music_transcription(project, turn.context, observed, 'historical-before-cancel')
    clip, = project.clips()
    project.update_clip(clip.clip_id, gain=.5)
    turn.finish({'status': 'cancelled'})
    store.copy_project(parent, child)

    fork = Project(store.path(child) / 'project')
    reopened = TurnContext.create(fork.root, 'Inspect copied evidence')
    assert fork.clip(clip.clip_id).gain == 1
    assert fork.midi(stored['midi_id'])['notes'] == [note()]
    assert stored in reopened.available_observations()


def test_render_identity_is_distinct_from_source_and_old_evidence_survives_edit(music, historic_transcription):
    project = music.project
    render = project.export()
    music.context.record_render(render)
    observed = music.audio_sources.region(render_id=render['render_id'],
                                          start_seconds=1, end_seconds=2).observed
    output = store_music_transcription(project, music.context, observed, 'historical-render')
    project.update_clip(project.clips()[0].clip_id, gain=2)

    reopened = Project(project.root)
    assert historic_transcription['midi_id'] != output['midi_id']
    assert reopened.midi(output['midi_id'])['observed']['render_id'] == render['render_id']
    assert reopened.midi(historic_transcription['midi_id'])['observed']['sample_id'] == project.original_sample_id
    assert output in TurnContext.load(music.context.directory).available_observations()
