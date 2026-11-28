"""CPU evidence fixtures: known power, source edges and phase-safe channels."""
import importlib
import json

import numpy as np
import pytest


def functions():
    return importlib.import_module('speech_agent.perception.features')


def impulse(seconds=1, times=(.3,), amplitudes=(1,), rate=16000):
    data = np.zeros((round(seconds*rate), 1))
    for time, amplitude in zip(times, amplitudes):
        data[min(len(data)-1, round(time*rate)), 0] = amplitude
    return data


def test_silence_has_no_candidates_or_peaks_and_finite_curve():
    features = functions()
    data = np.zeros((16000, 2))
    transient = features.transients(data, 16000)
    result = features.envelope(data, 16000)
    assert transient['energy_candidates'] == []
    assert transient['spectral_candidates'] == []
    assert result['peaks'] == []
    assert all(point['rms'] == 0 for point in result['rms_curve'])
    json.dumps([transient, result], allow_nan=False)


def test_impulse_is_found_by_both_methods_and_rms_is_known():
    features = functions()
    data = impulse()
    result = features.transients(data, 16000)
    for method in ('energy_candidates', 'spectral_candidates'):
        assert len(result[method]) == 1
        assert abs(result[method][0]['time_seconds']-.3) <= .02
        assert result[method][0]['strength'] > 0
    curve = features.envelope(data, 16000, candidate_times=[.3])
    # A unit impulse in a 320-sample rectangular RMS window has RMS sqrt(1/320).
    assert max(point['rms'] for point in curve['rms_curve']) == pytest.approx(.05590169943749474)
    measurement = curve['candidate_measurements'][0]
    assert 0 <= measurement['time_to_peak_seconds'] <= .08
    assert measurement['decay_censored'] is False
    assert measurement['decay_seconds'] <= .03


def test_antiphase_stereo_matches_mono_power_and_flux():
    features = functions()
    mono = impulse(times=(.2, .6), amplitudes=(1, .7))
    stereo = np.column_stack((mono[:, 0], -mono[:, 0]))
    a, b = features.transients(mono, 16000), features.transients(stereo, 16000)
    assert a['energy_candidates'] == b['energy_candidates']
    assert a['spectral_candidates'] == b['spectral_candidates']
    assert features.envelope(mono, 16000)['rms_curve'] == features.envelope(stereo, 16000)['rms_curve']


def test_weak_events_global_floor_and_dense_events_merge_strongest():
    features = functions()
    weak = features.transients(impulse(times=(.2, .6), amplitudes=(1, .001)), 16000)
    assert len(weak['energy_candidates']) == 1
    assert len(weak['spectral_candidates']) == 1
    dense = features.transients(impulse(times=(.2, .25), amplitudes=(.3, 1)), 16000)
    assert len(dense['energy_candidates']) == 1
    assert abs(dense['energy_candidates'][0]['time_seconds']-.25) <= .02
    separate = features.transients(impulse(times=(.2, .4), amplitudes=(1, 1)), 16000)
    assert len(separate['energy_candidates']) == 2
    assert any('weak' in warning.lower() for warning in dense['warnings'])


def test_start_and_end_impulses_are_explicitly_represented():
    result = functions().transients(impulse(times=(0, .9999375), amplitudes=(1, 1)), 16000)
    for key in ('energy_candidates', 'spectral_candidates'):
        assert any(item['time_seconds'] <= .02 for item in result[key])
        assert any(item['time_seconds'] >= .98 for item in result[key])
    assert any('edge' in warning.lower() for warning in result['warnings'])


def test_ringing_envelope_decay_and_next_candidate_censor():
    features = functions()
    time = np.arange(32000)/16000
    x = np.where(time >= .2, np.exp(-np.maximum(time-.2, 0)/.12), 0)[:, None]
    result = features.envelope(x, 16000, candidate_times=[.2])
    measure = result['candidate_measurements'][0]
    assert .24 < measure['decay_seconds'] < .32  # ln(10)*.12 = .27631 seconds.
    assert measure['decay_censored'] is False
    censored = features.envelope(x, 16000, candidate_times=[.2, .25])['candidate_measurements'][0]
    assert censored['decay_censored'] is True
    assert censored['censor_reason'] == 'next_candidate'
    assert censored['decay_seconds'] <= .05


def test_constant_power_has_start_candidate_and_no_false_decay():
    features = functions()
    data = np.full((16000, 1), .5)
    envelope = features.envelope(data, 16000, candidate_times=[0])
    assert all(point['rms'] == pytest.approx(.5) for point in envelope['rms_curve'])
    measure = envelope['candidate_measurements'][0]
    assert measure['decay_censored'] is True
    assert measure['censor_reason'] == 'excerpt_end'
    assert measure['peak_rms'] == .5
    assert features.transients(data, 16000)['energy_candidates'][0]['time_seconds'] == 0


def test_curve_is_bounded_and_downsample_interval_disclosed():
    result = functions().envelope(np.zeros((16000*30, 1)), 16000)
    assert len(result['rms_curve']) <= 1000
    assert result['curve_step_seconds'] >= .03
    assert result['rms_curve'][1]['time_seconds']-result['rms_curve'][0]['time_seconds'] == pytest.approx(result['curve_step_seconds'])
    assert result['parameters']['analysis_sample_rate'] == 16000


@pytest.mark.parametrize('data,rate', [(np.zeros(100), 16000), (np.zeros((0,1)),16000),
    (np.full((100,1),np.nan),16000), (np.zeros((100,1)),0), (np.zeros((100,0)),16000),
    (np.zeros((100,1)),True)])
def test_invalid_audio_rejected(data, rate):
    features = functions()
    for fn in (features.transients, features.envelope):
        with pytest.raises(ValueError): fn(data,rate)


@pytest.mark.parametrize('times', [[float('nan')], [-.1], [1.1], [True], [.2,.2]])
def test_invalid_candidate_times_rejected(times):
    with pytest.raises(ValueError): functions().envelope(np.zeros((16000,1)),16000,candidate_times=times)


def test_resampling_preserves_event_local_seconds():
    result = functions().transients(impulse(rate=24000), 24000)
    assert abs(result['energy_candidates'][0]['time_seconds']-.3) <= .02
    assert result['parameters']['analysis_sample_rate'] == 16000
    assert result['time_origin'] == 'excerpt_local'


def test_short_excerpt_censors_at_end_and_never_returns_outside_time():
    features = functions()
    data = np.ones((16,1))
    result = features.envelope(data,16000,candidate_times=[.0009])
    measurement = result['candidate_measurements'][0]
    assert measurement['candidate_time_seconds'] == .0009
    assert measurement['peak_time_seconds'] >= .0009
    assert measurement['decay_end_seconds'] <= .001
    json.dumps(result,allow_nan=False)


def test_merge_rejects_invalid_duration():
    for value in (0,-1,True,float('inf')):
        with pytest.raises(ValueError): functions().transients(impulse(),16000,merge_seconds=value)


def test_peak_search_excludes_next_candidate_sample():
    features = functions()
    data = np.zeros((16000,1))
    data[3200:3600] = .1
    data[4000:4400] = 1
    result = features.envelope(data,16000,candidate_times=[.2,.25])
    assert result['candidate_measurements'][0]['peak_rms'] == pytest.approx(.1)
    assert result['candidate_measurements'][0]['peak_time_seconds'] < .25
    assert result['candidate_measurements'][1]['peak_rms'] == pytest.approx(1.)


def test_energy_strength_is_rms_increment_and_background_gate_suppresses_weak_rise():
    features = functions()
    result = features.transients(impulse(),16000)
    assert result['energy_candidates'][0]['strength'] == pytest.approx(.05590169943749474)
    data = np.full((16000,1),.2)
    data[8000:] = .3
    result = features.transients(data,16000)
    assert len(result['energy_candidates']) == 1
    assert result['energy_candidates'][0]['time_seconds'] == 0
    assert result['parameters']['energy_median_quantity'] == 'rms'


def test_energy_global_floor_is_relative_to_rms_not_to_small_increments():
    data = np.concatenate((np.full(16000,.01),np.linspace(.01,1,16000*3)))[:,None]
    result = functions().transients(data,16000)
    assert result['energy_candidates'] == []
    assert result['parameters']['energy_global_floor_quantity'] == 'max_rms'


def test_five_ms_event_peak_support_excludes_next_candidate_even_in_fallback():
    data = np.zeros((16000,1))
    data[3200:3280] = .1
    data[3280:3440] = 1
    result = functions().envelope(data,16000,candidate_times=[.2,.205])
    first,second = result['candidate_measurements']
    # The shortened first window contains80 samples at .1 plus160 zeros.
    assert first['peak_rms'] == pytest.approx(.05773502691896258)
    assert first['peak_rms'] <= .1
    assert first['peak_support_end_seconds'] <= .205
    assert first['peak_support_shortened'] is True
    assert first['peak_search_censored'] is True
    assert first['decay_end_seconds'] <= .205
    assert second['peak_rms'] > first['peak_rms']
