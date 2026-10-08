"""Bounded references for task facts and completion, never full note inventories."""
import copy

_FIELDS = ('observation_id', 'kind', 'label', 'midi_id', 'candidate_midi_id', 'reference_midi_id',
           'observed', 'reference_observed', 'completion_status', 'generation_complete',
           'coverage_seconds', 'question', 'answer', 'uncertainty', 'model', 'parameters',
           'warnings', 'summary', 'observation_ids', 'measurements', 'semantics',
           'answer_time_coordinates', 'matched_count', 'unmatched_candidate_count',
           'unmatched_reference_count', 'instrument_difference_count', 'unavailable_offset_match_count',
           'alignment', 'onset_tolerance_seconds', 'offset_tolerance_seconds', 'offset_ratio')


def concise_observation(record):
    result = {key: copy.deepcopy(record[key]) for key in _FIELDS if key in record}
    for key in ('answer', 'question', 'uncertainty', 'semantics'):
        if isinstance(result.get(key), str): result[key] = result[key][:2000]
    for key in ('warnings',):
        if key in result: result[key] = [str(item)[:500] for item in result[key][:10]]
    if 'inputs' in record:
        result['inputs'] = [{key: copy.deepcopy(item[key]) for key in
                            ('label', 'observed', 'coverage_seconds', 'time_origin', 'source_offset_seconds', 'model_time_origin') if key in item}
                            for item in record['inputs']]
    return result
