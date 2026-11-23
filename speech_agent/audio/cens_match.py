"""CENS subsequence matching followed by an exact-duration audio crop.

Executed in a bounded subprocess. This module also offers a diagnostic file CLI;
the Agent-facing caller separately enforces YuE2-edit-tool provenance.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ANALYSIS_SR = 22050
HOP = 512
DOWNSAMPLE = 4
SMOOTH_FRAMES = 21
MAX_CELLS = 8_000_000
METHOD = 'cens-subsequence-dtw-v2'
DEFAULTS = dict(min_duration_ratio=.8, max_duration_ratio=1.25,
                max_mean_cost=.4, ambiguity_margin=.02)


def _select_profile(ref_duration: float, gen_duration: float):
    """Adaptively choose temporal resolution, chroma smoothing, and onset weight."""
    if ref_duration < 10.0:
        profile = 'short'
        feature_type = 'chroma_cqt'
        downsample = 1
        smooth_frames = 3
        onset_weight = 0.25
    elif ref_duration < 25.0:
        profile = 'medium'
        feature_type = 'chroma_cens'
        downsample = 2
        smooth_frames = 7
        onset_weight = 0.15
    else:
        profile = 'long'
        feature_type = 'chroma_cens'
        downsample = DOWNSAMPLE
        smooth_frames = SMOOTH_FRAMES
        onset_weight = 0.0

    # Respect MAX_CELLS budget by increasing downsample if needed.
    while True:
        frame_seconds = HOP * downsample / ANALYSIS_SR
        estimated = (math.ceil(ref_duration / frame_seconds) + 1) * (
            math.ceil(gen_duration / frame_seconds) + 1
        )
        if estimated <= MAX_CELLS or downsample >= 16:
            break
        downsample *= 2

    return dict(
        profile=profile,
        feature_type=feature_type,
        hop_length=HOP,
        downsample=downsample,
        smooth_frames=smooth_frames,
        onset_weight=onset_weight,
        frame_seconds=HOP * downsample / ANALYSIS_SR,
    )


def _pool_max(arr: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return arr
    n = len(arr)
    pad = (-n) % factor
    if pad:
        arr = np.pad(arr, (0, pad), mode='edge')
    return arr.reshape(-1, factor).max(axis=1)


def _features(path, *, hop_length=HOP, downsample=DOWNSAMPLE,
              smooth_frames=SMOOTH_FRAMES, feature_type='chroma_cens'):
    import librosa
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import resample_poly

    audio, sr = sf.read(path, dtype='float32', always_2d=True)
    if not np.isfinite(audio).all():
        raise ValueError('Audio contains non-finite samples')
    mono = audio.mean(axis=1)
    if sr != ANALYSIS_SR:
        divisor = math.gcd(sr, ANALYSIS_SR)
        mono = resample_poly(mono, ANALYSIS_SR // divisor, sr // divisor)

    if feature_type == 'chroma_cqt':
        chroma = librosa.feature.chroma_cqt(
            y=mono, sr=ANALYSIS_SR, hop_length=hop_length, tuning=0, norm=None
        )
        if smooth_frames and smooth_frames > 1:
            chroma = uniform_filter1d(chroma, size=smooth_frames, axis=1, mode='nearest')
        chroma = chroma[:, ::downsample]
        chroma = chroma / np.maximum(np.linalg.norm(chroma, axis=0, keepdims=True), 1e-12)
    else:
        # CQT folds octaves; CENS uses L1 normalization, quantization, Hann smoothing, L2.
        chroma = librosa.feature.chroma_cens(
            y=mono, sr=ANALYSIS_SR, hop_length=hop_length, tuning=0,
            win_len_smooth=smooth_frames, norm=2
        )[:, ::downsample]

    rms_raw = librosa.feature.rms(y=mono, frame_length=2048, hop_length=hop_length)[0]
    rms = rms_raw[::downsample][:chroma.shape[1]]
    active = (rms > max(float(rms.max(initial=0)) * 10**(-45/20), 1e-6))

    onset_raw = librosa.onset.onset_strength(y=mono, sr=ANALYSIS_SR, hop_length=hop_length)
    onset = _pool_max(onset_raw, downsample)[:chroma.shape[1]]
    scale = float(np.quantile(onset[active], 0.98)) if active.any() else float(onset.max(initial=0.0))
    if scale > 1e-6:
        onset = np.clip(onset / scale, 0.0, 1.0)
    else:
        onset = np.zeros_like(onset)

    return chroma.astype('float64'), onset.astype('float64'), active


def _onset_corr(ox: np.ndarray, oy_seg: np.ndarray) -> float:
    if len(ox) < 3 or len(oy_seg) < 3:
        return 0.0
    if len(oy_seg) != len(ox):
        oy_seg = np.interp(np.linspace(0, len(oy_seg) - 1, len(ox)), np.arange(len(oy_seg)), oy_seg)
    a = ox - ox.mean()
    b = oy_seg - oy_seg.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def _fit_reference_duration(seed, target_frames, info, frame_seconds, costs, chroma_costs,
                            ox, oy, active_x, active_y, steps, weights_mul, weights_add,
                            onset_weight=0.0):
    """Score exact-length windows that contain, or are contained in, the seed."""
    from librosa.sequence import dtw

    start, end = seed['start_frame'], seed['end_frame']
    # The two extremes put the whole adjustment at one end. Intermediate
    # starts split it across both ends. Clamp the search to real audio.
    low, high = sorted((start, end - target_frames))
    low = max(0, low)
    high = min(info.frames - target_frames, high)
    hop = frame_seconds * info.samplerate
    grid = range(math.ceil(low / hop), math.floor(high / hop) + 1)
    starts = sorted({low, high, *(round(index * hop) for index in grid)})
    width = min(costs.shape[1], max(2, round(target_frames / hop)))
    offsets = np.minimum(np.rint(np.asarray(starts) / hop).astype(int), costs.shape[1] - width)

    # For long clips, screen every position with CENS cosine cost before
    # running full DTW on the best windows and both extremes.
    budget = max(2, min(64, 2 * MAX_CELLS // (costs.shape[0] * width)))
    indices = range(len(starts))
    if len(starts) > budget:
        columns = np.arange(width)
        rows = np.rint(np.linspace(0, costs.shape[0] - 1, width)).astype(int)
        scores = np.array([costs[rows, offset + columns].mean() for offset in offsets])
        indices = sorted({0, len(starts) - 1, *np.argsort(scores, kind='stable')[:budget - 2]})

    best = None
    best_key = (math.inf, math.inf)
    for index in indices:
        offset = offsets[index]
        accumulated, path = dtw(C=costs[:, offset:offset + width],
                                step_sizes_sigma=steps, weights_mul=weights_mul,
                                weights_add=weights_add)
        path = path[::-1].copy()
        path[:, 1] += offset
        valid = active_x[path[:, 0]]
        generated = path[valid, 1]
        if not generated.size or active_y[generated].mean() < .6:
            continue
        local = costs[path[valid, 0], generated]
        local_chroma = chroma_costs[path[valid, 0], generated]
        onset_corr = _onset_corr(ox[active_x], oy[offset:offset + width]) if onset_weight > 0 else 0.0
        acc_cost = float(accumulated[-1, -1] / costs.shape[0])
        rerank_score = acc_cost - (0.08 * onset_corr if onset_weight > 0 else 0.0)
        key = (rerank_score, abs(starts[index] - start))
        if key >= best_key:
            continue
        best_key = key
        fitted_start = starts[index]
        fitted_end = fitted_start + target_frames
        moves = np.diff(path, axis=0)
        best = dict(start_frame=fitted_start, end_frame=fitted_end,
                    start_seconds=fitted_start / info.samplerate,
                    end_seconds=fitted_end / info.samplerate,
                    duration_seconds=target_frames / info.samplerate,
                    mean_cosine_cost=float(local.mean()),
                    mean_chroma_cost=float(local_chroma.mean()),
                    p90_cosine_cost=float(np.quantile(local, .9)),
                    accumulated_cost_per_reference_frame=acc_cost,
                    onset_correlation=onset_corr,
                    rerank_score=rerank_score,
                    non_diagonal_fraction=float(np.mean(np.any(moves != 1, axis=1))),
                    active_fraction=float(active_y[generated].mean()), path=path)
    return best


def align_files(reference_path, generated_path, *, output_dir=None, **options):
    import librosa
    from scipy.signal import find_peaks

    unknown = options.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError('Unknown matching option: ' + sorted(unknown)[0])
    parameters = DEFAULTS | options
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) for v in parameters.values()):
        raise ValueError('Matching options must be finite numbers')
    low, high = parameters['min_duration_ratio'], parameters['max_duration_ratio']
    if not .5 <= low <= high <= 2:
        raise ValueError('Duration ratios must satisfy 0.5 <= min <= max <= 2')
    if not 0 < parameters['max_mean_cost'] <= 1 or not 0 <= parameters['ambiguity_margin'] <= 1:
        raise ValueError('Invalid cost or ambiguity threshold')
    info_x, info_y = sf.info(reference_path), sf.info(generated_path)
    for info in (info_x, info_y):
        if not .5 <= info.duration <= 600 or info.frames * info.channels > 60_000_000:
            raise ValueError('Matching supports 0.5--600 second files, at most 60M channel samples')
    prof = _select_profile(info_x.duration, info_y.duration)
    hop_length = prof['hop_length']
    downsample = prof['downsample']
    smooth_frames = prof['smooth_frames']
    feature_type = prof['feature_type']
    onset_weight = prof['onset_weight']
    frame_seconds = prof['frame_seconds']
    estimated = (math.ceil(info_x.duration / frame_seconds)+1) * (math.ceil(info_y.duration / frame_seconds)+1)
    if estimated > MAX_CELLS:
        raise ValueError(f'CENS DTW matrix would exceed {MAX_CELLS} cells')
    result = dict(method=METHOD, status='no_match',
                  reference_duration_seconds=info_x.duration,
                  generated_duration_seconds=info_y.duration,
                  parameters=parameters,
                  analysis=dict(profile=prof['profile'], feature_type=feature_type,
                      sample_rate=ANALYSIS_SR, hop_length=hop_length,
                      downsample=downsample, feature_rate_hz=1/frame_seconds,
                      smoothing_frames=smooth_frames,
                      smoothing_seconds=smooth_frames*hop_length/ANALYSIS_SR,
                      onset_weight=onset_weight,
                      tuning=0, transposition_search=False,
                      steps=[[1, 1], [1, 2], [2, 1]],
                      step_multipliers=[1., 2., 2.], step_penalties=[0., .05, .05]),
                  warnings=[])
    target_frames = round(info_x.frames * info_y.samplerate / info_x.samplerate)
    result['target_frames'] = target_frames
    if info_y.frames < target_frames:
        result['reason'] = 'generated_audio_shorter_than_reference'
        return result
    x, ox, active_x = _features(reference_path, hop_length=hop_length, downsample=downsample,
                                smooth_frames=smooth_frames, feature_type=feature_type)
    y, oy, active_y = _features(generated_path, hop_length=hop_length, downsample=downsample,
                                smooth_frames=smooth_frames, feature_type=feature_type)
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output/'features.npz', reference_cens=x, generated_cens=y,
                            reference_onset=ox, generated_onset=oy,
                            active_reference=active_x, active_generated=active_y)
    if active_x.sum() < 8 or active_x.mean() < .2 or active_y.sum() < 8:
        result['reason'] = 'insufficient_non_silent_content'
        return result
    xn = x / np.maximum(np.linalg.norm(x, axis=0), 1e-12)
    yn = y / np.maximum(np.linalg.norm(y, axis=0), 1e-12)
    chroma_costs = np.clip(1 - xn.T @ yn, 0, 1)
    if onset_weight > 0:
        onset_costs = np.abs(ox[:, None] - oy[None, :])
        costs = (1.0 - onset_weight) * chroma_costs + onset_weight * onset_costs
    else:
        costs = chroma_costs.copy()
    # Silence must not masquerade as harmonic agreement.
    costs[:, ~active_y] = 1.
    costs[~active_x, :] = .5
    costs[np.ix_(~active_x, ~active_y)] = 0.
    chroma_costs[:, ~active_y] = 1.
    chroma_costs[~active_x, :] = .5
    chroma_costs[np.ix_(~active_x, ~active_y)] = 0.
    steps = np.array([[1, 1], [1, 2], [2, 1]])
    weights_mul = np.array([1., 2., 2.])
    weights_add = np.array([0., .05, .05])
    accumulated, used_steps = librosa.sequence.dtw(
        C=costs, subseq=True, step_sizes_sigma=steps,
        weights_mul=weights_mul,
        weights_add=weights_add,
        backtrack=False, return_steps=True)
    curve = accumulated[-1] / len(x.T)
    peaks, _ = find_peaks(-curve, distance=max(1, round(.25/frame_seconds)))
    endpoints = np.unique(np.r_[peaks, np.argmin(curve), len(curve)-1])
    candidates = []
    for end in endpoints[np.argsort(curve[endpoints])[:200]]:
        if not math.isfinite(curve[end]):
            continue
        # librosa prepends three disabled default moves before the custom moves.
        path = librosa.sequence.dtw_backtracking(used_steps, step_sizes_sigma=steps,
                                                subseq=True, start=int(end))[::-1]
        start = int(path[0, 1])
        start_time = max(0., start * frame_seconds)
        end_time = min(info_y.duration, (int(end) + 1) * frame_seconds)
        duration = end_time - start_time
        ratio = duration / info_x.duration
        if not low <= ratio <= high:
            continue
        valid = active_x[path[:, 0]]
        if not valid.any():
            continue
        local = costs[path[valid, 0], path[valid, 1]]
        local_chroma = chroma_costs[path[valid, 0], path[valid, 1]]
        active_fraction = float(active_y[path[valid, 1]].mean())
        if active_fraction < .6:
            continue
        moves = np.diff(path, axis=0)
        onset_corr = _onset_corr(ox[active_x], oy[start:int(end) + 1]) if onset_weight > 0 else 0.0
        candidates.append(dict(start_frame=max(0, round(start_time*info_y.samplerate)),
            end_frame=min(info_y.frames, round(end_time*info_y.samplerate)),
            start_seconds=start_time, end_seconds=end_time,
            duration_seconds=duration, duration_ratio=ratio,
            mean_cosine_cost=float(local.mean()),
            mean_chroma_cost=float(local_chroma.mean()),
            p90_cosine_cost=float(np.quantile(local, .9)),
            accumulated_cost_per_reference_frame=float(curve[end]),
            onset_correlation=onset_corr,
            non_diagonal_fraction=float(np.mean(np.any(moves != 1, axis=1))) if len(moves) else 0.,
            active_fraction=active_fraction, path=path))
    # The single best subsequence path per endpoint may violate duration bounds
    # even when a second-best, admissible path exists. Search bounded windows too,
    # using diagonal CENS retrieval seeds, then full global DTW within each window.
    # This remains audio-only CENS + DTW, never ABC timing or forced tail trimming.
    if not candidates:
        from scipy.signal import correlate
        seeds = []
        for ratio in np.linspace(low, high, 7):
            width = round(info_x.duration / frame_seconds * ratio)
            if width < 2 or width > y.shape[1]:
                continue
            positions = np.linspace(0, x.shape[1]-1, width)
            template = np.vstack([np.interp(positions, np.arange(x.shape[1]), row) for row in xn])
            similarity = sum(correlate(row_y, row_x, mode='valid', method='fft')
                             for row_x, row_y in zip(template, yn)) / width
            minima, _ = find_peaks(similarity, distance=max(1, round(.5/frame_seconds)))
            starts = np.unique(np.r_[minima, np.argmax(similarity), 0, len(similarity)-1])
            for start in starts[np.argsort(-similarity[starts])[:12]]:
                seeds.append((float(similarity[start]), int(start), width))
        seeds.sort(reverse=True)
        result['analysis']['bounded_window_refinement'] = True
        for _, start, width in seeds[:32]:
            matrix = costs[:, start:start+width]
            d, path = librosa.sequence.dtw(
                C=matrix, step_sizes_sigma=steps,
                weights_mul=weights_mul, weights_add=weights_add)
            path = path[::-1]
            path[:, 1] += start
            end = start+width-1
            start_time = start*frame_seconds
            end_time = min(info_y.duration, (end+1)*frame_seconds)
            ratio = (end_time-start_time)/info_x.duration
            if not low <= ratio <= high:
                continue
            valid = active_x[path[:, 0]]
            local = costs[path[valid, 0], path[valid, 1]]
            local_chroma = chroma_costs[path[valid, 0], path[valid, 1]]
            active_fraction = float(active_y[path[valid, 1]].mean())
            if not len(local) or active_fraction < .6:
                continue
            moves = np.diff(path, axis=0)
            onset_corr = _onset_corr(ox[active_x], oy[start:end + 1]) if onset_weight > 0 else 0.0
            candidates.append(dict(start_frame=max(0, round(start_time*info_y.samplerate)),
                end_frame=min(info_y.frames, round(end_time*info_y.samplerate)),
                start_seconds=start_time, end_seconds=end_time,
                duration_seconds=end_time-start_time, duration_ratio=ratio,
                mean_cosine_cost=float(local.mean()),
                mean_chroma_cost=float(local_chroma.mean()),
                p90_cosine_cost=float(np.quantile(local, .9)),
                accumulated_cost_per_reference_frame=float(d[-1, -1]/x.shape[1]),
                onset_correlation=onset_corr,
                non_diagonal_fraction=float(np.mean(np.any(moves != 1, axis=1))),
                active_fraction=active_fraction, path=path))
    candidates.sort(key=lambda row: row['accumulated_cost_per_reference_frame'])
    distinct = []
    for candidate in candidates:
        def overlap(other):
            common = max(0, min(candidate['end_frame'], other['end_frame'])
                         - max(candidate['start_frame'], other['start_frame']))
            return common / min(candidate['end_frame']-candidate['start_frame'],
                                other['end_frame']-other['start_frame'])
        if all(overlap(other) < .5 for other in distinct):
            distinct.append(candidate)
        if len(distinct) == 5:
            break
    result['candidates'] = [{k: v for k, v in row.items() if k != 'path'} for row in distinct]
    if not distinct:
        result['reason'] = 'no_path_in_duration_and_activity_limits'
        return result
    result['initial_candidate'] = result['candidates'][0]
    if distinct[0]['mean_cosine_cost'] > parameters['max_mean_cost']:
        result['reason'] = 'cost_above_threshold'
        return result

    # Refine Top-K distinct candidates to exact reference duration and rerank.
    refined = []
    for cand in distinct:
        if cand['end_frame'] - cand['start_frame'] != target_frames:
            fit = _fit_reference_duration(
                cand, target_frames, info_y, frame_seconds, costs, chroma_costs,
                ox, oy, active_x, active_y, steps, weights_mul, weights_add,
                onset_weight=onset_weight,
            )
            if fit is None:
                continue
            fit['duration_ratio'] = fit['duration_seconds'] / info_x.duration
            refined.append(fit)
        else:
            cand_copy = dict(cand)
            cand_copy['rerank_score'] = cand['accumulated_cost_per_reference_frame'] - (
                0.08 * cand.get('onset_correlation', 0.0) if onset_weight > 0 else 0.0
            )
            refined.append(cand_copy)

    if not refined:
        result['reason'] = 'no_active_exact_duration_window'
        return result

    refined.sort(key=lambda row: row['rerank_score'])
    best = refined[0]
    if len(refined) > 1:
        margin = refined[1]['mean_cosine_cost'] - best['mean_cosine_cost']
        result['alternative_cost_margin'] = margin
        if margin < parameters['ambiguity_margin']:
            result['warnings'].append('ambiguous_repeated_content: review non-overlapping alternatives')
    result['refined_candidates'] = [{k: v for k, v in row.items() if k != 'path'} for row in refined]
    result['best_candidate'] = {k: v for k, v in best.items() if k != 'path'}
    if best['mean_cosine_cost'] > parameters['max_mean_cost']:
        result['reason'] = 'exact_duration_cost_above_threshold'
        return result
    if best['non_diagonal_fraction'] > .25:
        result['warnings'].append('substantial_time_warping: crop does not change speed or remove internal improvisation')
    result.update(status='matched', start_frame=best['start_frame'], end_frame=best['end_frame'],
                  start_seconds=best['start_frame']/info_y.samplerate,
                  end_seconds=best['end_frame']/info_y.samplerate,
                  retained_duration_seconds=(best['end_frame']-best['start_frame'])/info_y.samplerate,
                  sample_rate=info_y.samplerate, generated_frames=info_y.frames)
    if not 0 <= result['start_frame'] < result['end_frame'] <= info_y.frames:
        raise ValueError('Invalid matching bounds; no crop created')
    result['warnings'].append('alignment_is_not_a_perceptual_quality_verdict')
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output/'alignment.npz', reference_cens=x, generated_cens=y,
            active_reference=active_x, active_generated=active_y,
            cost_matrix=costs.astype('float32'), endpoint_cost=curve, path=best['path'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference')
    parser.add_argument('--generated')
    parser.add_argument('--output-dir')
    args = parser.parse_args()
    if args.reference or args.generated:
        if not args.reference or not args.generated or not args.output_dir:
            parser.error('--reference, --generated and --output-dir are required together')
        request = dict(reference_path=args.reference, generated_path=args.generated,
                       output_dir=args.output_dir)
    else:
        request = json.load(sys.stdin)
    result = align_files(**request)
    if request.get('output_dir'):
        path = Path(request['output_dir'])/'alignment.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
