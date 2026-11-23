"""CENS crop playback registration; legacy prepare_duration is inactive audit code."""
from __future__ import annotations

import copy
import hashlib
import math
import re
from fractions import Fraction

from speech_agent.execution.operations import OperationLog
from speech_agent.models.score_timing import generation_timing

POLICY = 'yue2-content-first-v1'


def _edge_padding_present(abc, crop):
    """Only map exporter padding when the supplied native score still has those rests."""
    units = re.findall(r'^L:\s*(\d+/\d+)\s*$', abc or '', re.M)
    meters = re.findall(r'^M:\s*(\d+/\d+)\s*$', abc or '', re.M)
    if len(set(units)) != 1 or len(set(meters)) != 1:
        return False
    unit, meter = Fraction(units[0]), Fraction(meters[0])
    voices, voice, body = {}, 'default', False
    for raw in abc.splitlines():
        line = raw.split('%', 1)[0].strip()
        if re.match(r'^[A-Za-z]:', line):
            if line.startswith('V:'):
                voice = line[2:].split()[0]
            body = body or line.startswith('K:')
            continue
        if body and line:
            voices.setdefault(voice, []).extend(part.strip() for part in line.split('|') if part.strip())
    if not voices:
        return False
    for side, index in (('first', 0), ('last', -1)):
        expected = crop[side + '_measure_padding'].get('added_whole_notes')
        if expected is None:
            return False
        expected = Fraction(expected)
        for bars in voices.values():
            bar = re.sub(r'"[^"\n]*"', '', bars[index])
            if re.fullmatch(r'Z\d*', bar):
                rest = meter
            else:
                tokens = re.findall(r'(?:\^{1,2}|_{1,2}|=)?[A-Ga-gz][,\x27]*\d*(?:/\d*)?', bar)
                rest = Fraction(0)
                for token in tokens if side == 'first' else reversed(tokens):
                    if not token.startswith('z'):
                        break
                    length = token[1:]
                    if '/' in length:
                        numerator, denominator = length.split('/')
                        multiplier = Fraction(int(numerator or 1), int(denominator or 2))
                    else:
                        multiplier = Fraction(int(length or 1))
                    rest += multiplier * unit
            if rest < expected:
                return False
    return True


def prepare_duration(context, *, frames, sample_rate):
    """Select source-frame bounds without listening, altering audio, or rejecting it."""
    duration = frames / sample_rate
    result = dict(policy=POLICY, status='ready', branch='unconditioned',
                  source_frames=frames, sample_rate=sample_rate,
                  start_frame=0, end_frame=frames, source_offset=0., source_end=duration,
                  retained_duration_seconds=duration, duration_eligible=True,
                  duration_is_selection_criterion=False, warnings=[])
    result.update(transcription_id=context.get('transcription_id'),
                  source_sample_id=context.get('source_sample_id'),
                  transcription_coverage_seconds=context.get('transcription_coverage_seconds'),
                  input_abc_sha256=hashlib.sha256((context.get('input_abc') or '').encode()).hexdigest(),
                  transcription_abc_sha256=hashlib.sha256(
                      (context.get('transcription_abc') or '').encode()).hexdigest())
    if not context.get('transcription_id'):
        return result
    # Recompute from the immutable model-operation evidence, never an agent's todo.
    source_duration = context.get('source_duration_seconds')
    transcription = dict(observation_id=context['transcription_id'],
                         sample_id=context.get('source_sample_id'),
                         abc=context.get('transcription_abc'), timing={
                             'source_duration_seconds': source_duration,
                             'coverage_seconds': context.get('transcription_coverage_seconds'),
                             'first_measure_padding': context.get('first_measure_padding', {}),
                             'last_measure_padding': context.get('last_measure_padding', {})})
    timing = generation_timing(context.get('input_abc'), duration, transcription)
    result.update(calculation_basis='input_abc', source_duration_seconds=source_duration,
                  timing_comparison=timing['timing_comparison'],
                  mapping_assumption='preserved_edge_padding_fraction')

    def warn(branch, message):
        result['branch'] = branch
        result['warnings'].append(message)
        return result

    head, tail = (timing['crop_timing'][key] for key in ('head_seconds', 'tail_seconds'))
    finite = lambda x: (isinstance(x, (float, int)) and not isinstance(x, bool)
                        and math.isfinite(x))
    if (not finite(source_duration) or source_duration <= 0
            or any(not finite(x) or x < 0 for x in (head, tail))):
        return warn('untrimmed_missing_evidence',
                    'Timing evidence is incomplete. Retain the original audio and judge content; '
                    'do not infer zero padding or exclude this candidate for duration.')
    if not _edge_padding_present(context.get('input_abc'), timing['crop_timing']):
        return warn('untrimmed_changed_padding',
                    'Inserted edge rests cannot be confirmed in the actual input ABC. Retain '
                    'original audio rather than cropping musical notes; compare on content.')
    start, end = round(head * sample_rate), frames - round(tail * sample_rate)
    result.update(nominal_head_seconds=head, nominal_tail_seconds=tail,
                  nominal_start_frame=start, nominal_end_frame=end)
    if not 0 <= start < end <= frames:
        return warn('untrimmed_invalid_crop',
                    'Calculated padding leaves no valid audio span. Retain the original for '
                    'content assessment; no crop was applied.')
    error = ((end - start) / sample_rate - source_duration) / source_duration
    result['nominal_signed_error'] = error
    result['extra_tail_trim_seconds'] = 0.
    comparison = timing['timing_comparison']['status']
    # Compare in frame units: exact +/-5% must not change branches through float noise.
    tolerance = .05 + 1e-12
    if error < -tolerance:
        return warn('untrimmed_too_short',
                    'Padding crop would be more than 5% shorter than the source; skip the '
                    'entire crop and retain original audio. Candidate remains eligible on content.')
    if error > tolerance and comparison == 'unknown':
        return warn('untrimmed_unknown_score_timing',
                    'Cannot confirm whether score timing changed. Do not force source length; '
                    'retain original audio for content assessment.')
    if error > tolerance and comparison == 'same':
        final_end = start + round(source_duration * sample_rate)
        if not start < final_end <= end:
            return warn('untrimmed_invalid_crop', 'Extra-tail crop is invalid; retain original audio.')
        result['extra_tail_trim_seconds'] = (end - final_end) / sample_rate
        end = final_end
        branch = 'padding_and_extra_tail'
    elif error > tolerance:
        branch = 'padding_changed_score'
        result['warnings'].append('Changed tempo, meter or measure count exempts extra tail trimming; '
                                  'remaining duration difference is not a suitability failure.')
    else:
        branch = 'padding_within_tolerance'
    result.update(branch=branch, start_frame=start, end_frame=end,
                  source_offset=start / sample_rate, source_end=end / sample_rate,
                  retained_duration_seconds=(end - start) / sample_rate,
                  retained_signed_error=((end - start) / sample_rate - source_duration) / source_duration)
    return result


class DurationPreparation:
    def __init__(self, project, context):
        self.project, self.context = project, context

    def for_sample(self, sample_id):
        operations = OperationLog(self.project.root, lock=self.project.lock)
        current = operations.all_for_sample(
            sample_id, tool='YuE2-match-crop-tool', turn_id=self.context.id)
        origin = operations.for_sample(
            sample_id, tool='YuE2-match-crop-tool',
            turn_id=self.context.id if current else None)
        if not origin or origin['tool'] != 'YuE2-match-crop-tool':
            return None
        sample = self.project.sample(sample_id)
        alignment = origin['alignment']
        plan = dict(policy='yue2-' + alignment.get('method', 'cens-subsequence-dtw-v1'),
                    status='ready',
                    branch='cens_dtw_cropped_asset', sample_id=sample_id,
                    source_frames=len(sample.data), sample_rate=sample.sample_rate,
                    start_frame=0, end_frame=len(sample.data),
                    source_offset=0., source_end=sample.duration,
                    retained_duration_seconds=sample.duration,
                    duration_eligible=True, duration_is_selection_criterion=False,
                    source_sample_id=alignment['reference_sample_id'],
                    generated_sample_id=alignment['input_sample_id'],
                    matched_generated_start_frame=alignment['start_frame'],
                    matched_generated_end_frame=alignment['end_frame'],
                    warnings=list(alignment['warnings']))
        plans = self.context.state.setdefault('duration_preparations', {})
        if plans.get(sample_id) != plan:
            plans[sample_id] = copy.deepcopy(plan)
            self.context.save('duration_prepared', plan)
        return plan

    def playback_properties(self, sample_id, properties):
        """Resolve missing bounds; reject stale/default bounds before mutating Playing."""
        plan = self.for_sample(sample_id)
        properties = dict(properties)
        if plan is None:
            return properties
        sample = self.project.sample(sample_id)
        for key, frame in (('source_offset', plan['start_frame']), ('source_end', plan['end_frame'])):
            value = properties.get(key)
            if key in properties:
                actual = (len(sample.data) if key == 'source_end' and value is None
                          else round(value * sample.sample_rate))
                if actual != frame:
                    raise ValueError(f'YuE2 {sample_id} requires prepared bounds '
                                     f"[{plan['source_offset']}, {plan['source_end']}); "
                                     'use duration_preparation, not guessed/default source bounds')
            properties[key] = frame / sample.sample_rate
        return properties

    def validate_playlist(self, playlist):
        prepared = {}
        for clip in playlist['clips'].values():
            plan = self.for_sample(clip['source_id'])
            if plan is not None:
                self.playback_properties(clip['source_id'], clip)
                prepared[clip['source_id']] = plan
        return prepared

    def validate_comparison(self, comparison, playlist):
        """Keep judged frame bounds exact; symbolic preservation validity belongs to execution policy.

        Duration metadata alone is never evidence of missing music.
        """
        if not comparison or comparison.get('status') not in {'assessed','partial','selected'}:
            return
        # A complete render was judged, not the raw component samples. Its full
        # immutable playlist is validated by comparison.validate_winner.
        if comparison.get('winner_render_id'):
            return
        for clip in playlist['clips'].values():
            sample_id = clip['source_id']
            region = comparison.get('candidate_regions', {}).get(sample_id)
            if region is None:
                continue
            sample = self.project.sample(sample_id)
            start = round(clip['source_offset'] * sample.sample_rate)
            end = len(sample.data) if clip.get('source_end') is None else round(clip['source_end'] * sample.sample_rate)
            if (start, end) != (region['start_frame'], region['end_frame']):
                raise ValueError('Playback bounds differ from the compared candidate; '
                                 'restore the compared bounds before rendering or finishing')
