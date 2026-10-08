"""Phase-safe CPU measurements, with excerpt-local times and explicit limits.

These are numerical candidates and envelope measurements, not semantic events,
physical attack times, RT60 measurements or quality verdicts.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import find_peaks, resample_poly

ANALYSIS_RATE = 16000
HOP = 80
RMS_WINDOW = 320
FFT_WINDOW = 512
CURVE_LIMIT = 1000
LIST_LIMIT = 500
WARNINGS = [
    'Weak or rapid events may be missed or merged; candidates are not semantic event counts.',
    'Energy and spectral methods may disagree; strengths are method-specific, not confidence.',
    'Excerpt edges have partial windows; start/end candidates can reflect excerpt boundaries.',
]


def _finite(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be {"positive" if positive else "nonnegative"}')
    return float(value)


def _audio(data, sample_rate):
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError('sample_rate must be a positive integer')
    try:
        data = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError('Audio must be a numerical frame-by-channel array') from exc
    if data.ndim != 2 or not data.shape[0] or not data.shape[1] or not np.isfinite(data).all():
        raise ValueError('Audio must be finite nonempty frame-by-channel data')
    duration = len(data) / sample_rate
    if sample_rate != ANALYSIS_RATE:
        divisor = math.gcd(sample_rate, ANALYSIS_RATE)
        data = resample_poly(data, ANALYSIS_RATE//divisor, sample_rate//divisor, axis=0)
    return data, duration


def _rms(data):
    centers = np.arange(0, len(data), HOP)
    left = np.maximum(0, centers-RMS_WINDOW//2)
    right = np.minimum(len(data), centers+RMS_WINDOW//2)
    with np.errstate(over='raise', invalid='raise'):
        try:
            power = np.mean(data*data, axis=1)
            integral = np.concatenate(([0.], np.cumsum(power)))
            values = np.sqrt(np.maximum(0, (integral[right]-integral[left])/(right-left)))
        except FloatingPointError as exc:
            raise ValueError('Audio magnitude exceeds finite analysis range') from exc
    return centers / ANALYSIS_RATE, values, integral


def _supported_rms(integral, centers, stop_frame):
    centers = np.asarray(centers, dtype=int)
    left = np.maximum(0, centers-RMS_WINDOW//2)
    right = np.minimum(stop_frame, centers+RMS_WINDOW//2)
    return np.sqrt(np.maximum(0, (integral[right]-integral[left])/(right-left)))


def _local_maxima(values):
    """Include a rising start, a rising end and positive interior plateaus."""
    if not len(values) or np.max(values) <= 0:
        return []
    indices = find_peaks(values, plateau_size=True)[0].tolist()
    if len(values) == 1 or values[0] > values[1]: indices.insert(0, 0)
    if len(values)>1 and values[-1] > values[-2]: indices.append(len(values)-1)
    # A plateau starting at zero (e.g. a sustained source) is also an edge peak.
    if values[0] > 0 and (not indices or indices[0] != 0):
        plateau = np.flatnonzero(values != values[0])
        if not len(plateau) or values[plateau[0]] < values[0]: indices.insert(0, 0)
    return indices


def _merge(candidates, merge_seconds):
    """Strongest-first suppression keeps strongest candidates in each neighborhood."""
    selected = []
    for candidate in sorted(candidates, key=lambda item: (-item['strength'], item['time_seconds'])):
        if all(abs(candidate['time_seconds']-kept['time_seconds']) >= merge_seconds-1e-12 for kept in selected):
            selected.append(candidate)
    return sorted(selected, key=lambda item: item['time_seconds'])


def _candidates(times, strength, *, floor, multiplier=None, mad_multiplier=None, merge_seconds, rms=None):
    result = []
    global_floor = float(np.max(rms if rms is not None else strength))*floor
    for index in _local_maxima(strength):
        quantity = rms if rms is not None else strength
        history = quantity[max(0,index-80):index]
        median = float(np.median(history)) if len(history) else 0.
        if mad_multiplier is None:
            local = median*multiplier
        else:
            mad = float(np.median(np.abs(history-median))) if len(history) else 0.
            local = median+mad_multiplier*mad
        value = float(strength[index])
        local_pass = rms[index] >= local if rms is not None else value >= local
        if value > 0 and value >= global_floor and local_pass:
            result.append(dict(time_seconds=float(times[index]), strength=value))
    return _merge(result, merge_seconds)


def _flux(data):
    window = np.hanning(FFT_WINDOW)
    mask = np.fft.rfftfreq(FFT_WINDOW, 1/ANALYSIS_RATE) > 100
    centers = np.arange(0, len(data), HOP)
    padded = np.pad(data, ((FFT_WINDOW//2, FFT_WINDOW//2), (0,0)))
    previous, output = np.zeros(int(mask.sum())), []
    # A bounded batch avoids constructing an entire song's STFT in memory.
    for first in range(0, len(centers), 128):
        batch = centers[first:first+128]
        frames = padded[batch[:, None]+np.arange(FFT_WINDOW)[None, :]]
        spectrum = np.fft.rfft(frames*window[None,:,None], axis=1)/window.sum()
        magnitude = np.sqrt(np.mean(np.abs(spectrum)**2, axis=2))[:, mask]
        log = np.log1p(1000*magnitude)
        delta = np.maximum(0, log-np.vstack((previous,log[:-1])))
        output.extend(np.mean(delta,axis=1).tolist())
        previous = log[-1]
    return np.asarray(output)


def _transients(data, duration, merge_seconds):
    times, rms, _ = _rms(data)
    delta = np.maximum(0, rms-np.concatenate((np.zeros(min(4,len(rms))), rms[:-4])))
    spectral = _flux(data)
    energy_candidates = _candidates(times, delta, floor=.02, multiplier=2, merge_seconds=merge_seconds, rms=rms)
    spectral_candidates = _candidates(times, spectral, floor=.05, mad_multiplier=3, merge_seconds=merge_seconds)
    return dict(time_origin='excerpt_local', duration_seconds=duration,
                energy_candidates=energy_candidates[:LIST_LIMIT], spectral_candidates=spectral_candidates[:LIST_LIMIT],
                energy_candidates_total=len(energy_candidates), spectral_candidates_total=len(spectral_candidates),
                lists_truncated=max(len(energy_candidates),len(spectral_candidates))>LIST_LIMIT,
                parameters=dict(analysis_sample_rate=ANALYSIS_RATE, rms_window_seconds=.02, hop_seconds=.005,
                                energy_delta_seconds=.02, energy_global_relative_floor=.02,
                                energy_global_floor_quantity='max_rms',
                                energy_previous_median_seconds=.4, energy_local_median_multiplier=2,
                                energy_delta_quantity='rms', energy_median_quantity='rms', spectral_window_seconds=.032,
                                spectral_window='Hann', spectral_min_frequency_hz=100,
                                spectral_log='log(1+1000*magnitude)', spectral_global_relative_floor=.05,
                                spectral_previous_median_seconds=.4, spectral_mad_multiplier=3,
                                merge_seconds=merge_seconds, channel_combination='mean_power',
                                centered_windows=True, list_limit=LIST_LIMIT), warnings=list(WARNINGS))


def transients(data, sample_rate, *, merge_seconds=.08):
    merge_seconds = _finite(merge_seconds, 'merge_seconds', positive=True)
    data, duration = _audio(data, sample_rate)
    return _transients(data, duration, merge_seconds)


def envelope(data, sample_rate, *, candidate_times=None):
    data, duration = _audio(data, sample_rate)
    times, rms, integral = _rms(data)
    notices = list(WARNINGS) + ['Time-to-peak and decay are envelope measurements, not physical attack time or RT60.']
    if candidate_times is None:
        result = _transients(data, duration, .08)
        merged = _merge(result['energy_candidates']+result['spectral_candidates'], .08)
        candidates = [candidate['time_seconds'] for candidate in merged]
        notices.append('Default candidate times combine energy and spectral candidates using an 80ms merge.')
    else:
        if not isinstance(candidate_times, (list, tuple)):
            raise ValueError('candidate_times must be a sequence')
        candidates = [_finite(value, 'candidate time') for value in candidate_times]
        if any(value >= duration for value in candidates) or len(set(candidates)) != len(candidates):
            raise ValueError('Candidate times must be distinct and within the excerpt')
        candidates.sort()
    measurements = []
    for index, candidate in enumerate(candidates[:LIST_LIMIT]):
        next_candidate = candidates[index+1] if index+1<len(candidates) else duration
        support_end_frame = min(len(data), math.ceil(next_candidate*ANALYSIS_RATE))
        peak_end = min(candidate+.08, next_candidate, duration)
        # Centered RMS windows must finish before a subsequent candidate.
        safe_peak_end = min(peak_end, next_candidate-.01) if next_candidate<duration else peak_end
        eligible = np.flatnonzero((times>=candidate)&(times<=safe_peak_end))
        # A sub-hop candidate near the end still receives a real local window;
        # never label an earlier curve sample as its peak.
        center = min(len(data)-1, round(candidate*ANALYSIS_RATE))
        candidate_rms = float(_supported_rms(integral, [center], support_end_frame)[0])
        peak_times = np.concatenate(([candidate],times[eligible]))
        peak_values = np.concatenate(([candidate_rms],_supported_rms(integral, eligible*HOP, support_end_frame)))
        peak_index = int(np.argmax(peak_values))
        peak_time, peak = float(peak_times[peak_index]), float(peak_values[peak_index])
        peak_center = center if peak_index==0 else int(eligible[peak_index-1])*HOP
        peak_support_start = max(0,peak_center-RMS_WINDOW//2)
        peak_support_end = min(support_end_frame,peak_center+RMS_WINDOW//2)
        history_indices = np.flatnonzero((times>=candidate-.4)&(times<candidate))
        history = _supported_rms(integral, history_indices*HOP, support_end_frame)
        background = float(np.median(history)) if len(history) else 0.
        threshold = max(peak*.1, background*2)
        stop = min(next_candidate, peak_time+1, duration)
        reason = 'next_candidate' if next_candidate < duration and next_candidate <= peak_time+1 else (
            'one_second_limit' if peak_time+1 < duration else 'excerpt_end')
        decay_indices = np.flatnonzero((times>peak_time)&(times<stop))
        decay_rms = _supported_rms(integral, decay_indices*HOP, support_end_frame)
        crossing = decay_indices[decay_rms<=threshold]
        valid_peak = peak>0 and threshold<peak
        if len(crossing) and valid_peak:
            decay_time = float(times[int(crossing[0])])
            censored, reason = False, None
        else:
            decay_time, censored = stop, True
            if not valid_peak: reason = 'no_distinct_peak_above_background' if peak else 'no_positive_peak'
        measurements.append(dict(candidate_time_seconds=candidate, peak_time_seconds=peak_time,
                                 peak_rms=peak, time_to_peak_seconds=max(0.,peak_time-candidate),
                                 peak_support_start_seconds=peak_support_start/ANALYSIS_RATE,
                                 peak_support_end_seconds=peak_support_end/ANALYSIS_RATE,
                                 peak_support_shortened=peak_support_end-peak_support_start<RMS_WINDOW,
                                 peak_search_censored=safe_peak_end<candidate+.08,
                                 background_rms=background, decay_threshold_rms=threshold,
                                 decay_seconds=max(0.,decay_time-peak_time), decay_end_seconds=decay_time,
                                 decay_censored=censored, censor_reason=reason))
    stride = max(1, math.ceil(len(times)/CURVE_LIMIT))
    curve = [dict(time_seconds=float(times[i]), rms=float(rms[i])) for i in range(0,len(times),stride)]
    peaks = [dict(time_seconds=float(times[i]), rms=float(rms[i])) for i in _local_maxima(rms)]
    return dict(time_origin='excerpt_local', duration_seconds=duration, rms_curve=curve,
                curve_step_seconds=stride*.005, curve_downsample_factor=stride,
                peaks=peaks[:LIST_LIMIT], peaks_total=len(peaks), candidate_measurements=measurements,
                candidate_measurements_total=len(candidates), lists_truncated=max(len(peaks),len(candidates))>LIST_LIMIT,
                parameters=dict(analysis_sample_rate=ANALYSIS_RATE, rms_window_seconds=.02, hop_seconds=.005,
                                centered_windows=True, channel_combination='mean_power', peak_search_seconds=.08,
                                candidate_rms_support_clamped_to_next_candidate=True,
                                decay_peak_ratio=.1, background_previous_seconds=.4, background_median_multiplier=2,
                                decay_search_seconds=1., curve_limit=CURVE_LIMIT, list_limit=LIST_LIMIT),
                warnings=notices)
