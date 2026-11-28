"""Bounded references for task facts and completion, never full note inventories."""
import copy

_FIELDS = ('observation_id', 'kind', 'label', 'midi_id', 'candidate_midi_id', 'reference_midi_id',
           'observed', 'reference_observed', 'completion_status', 'generation_complete',
           'coverage_seconds', 'question', 'answer', 'uncertainty', 'model', 'parameters',
           'warnings', 'summary', 'observation_ids', 'measurements', 'semantics',
           'answer_time_coordinates', 'matched_count', 'unmatched_candidate_count',
           'unmatched_reference_count', 'instrument_difference_count', 'unavailable_offset_match_count',
           'alignment', 'onset_tolerance_seconds', 'offset_tolerance_seconds', 'offset_ratio',
           'energy_candidates_total', 'spectral_candidates_total', 'candidate_measurements_total',
           'peaks_total', 'lists_truncated', 'curve_step_seconds', 'curve_downsample_factor')

_MEASUREMENT_LIMIT = 8


def concise_observation(record):
    result = {key: copy.deepcopy(record[key]) for key in _FIELDS if key in record}
    if 'candidate_measurements' in record:
        result['candidate_measurements'] = copy.deepcopy(record['candidate_measurements'][:_MEASUREMENT_LIMIT])
        result['candidate_measurements_truncated'] = record.get('candidate_measurements_total',
            len(record['candidate_measurements'])) > len(result['candidate_measurements'])
    for key in ('answer', 'question', 'uncertainty', 'semantics'):
        if isinstance(result.get(key), str): result[key] = result[key][:2000]
    for key in ('warnings',):
        if key in result: result[key] = [str(item)[:500] for item in result[key][:10]]
    if 'inputs' in record:
        result['inputs'] = [{key: copy.deepcopy(item[key]) for key in
                            ('label', 'observed', 'coverage_seconds', 'time_origin', 'source_offset_seconds', 'model_time_origin') if key in item}
                            for item in record['inputs']]
    return result
