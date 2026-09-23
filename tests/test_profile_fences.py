"""Accept presentation wrappers without repairing or extracting invalid profiles."""
import json

import pytest

from speech_agent.audio_profile import parse_window_profile


def profile_text():
    return json.dumps({
        'summary': 'A voice says ```json; the marker is part of the observation.',
        'mixture': False,
        'sources': [{'id': 's1', 'kind': 'speech', 'caption': 'A clear voice.',
                     'layer': 'foreground', 'intervals': [{'start': 0., 'end': 1.}],
                     'language': 'en', 'segments': [{'start': 0., 'end': 1.,
                        'text': 'hello', 'delivery': 'neutral', 'uncertainty': None}]}],
        'overlaps': [], 'uncertainties': [], 'task_relevance': 'Speech is audible.',
    })


@pytest.mark.parametrize('opening', ['```json', '```JSON', '```'])
def test_profile_accepts_one_outer_fence_without_changing_content(opening):
    text = profile_text()
    result = parse_window_profile(f' \r\n{opening}\r\n{text}\r\n```\r\n ', 0., 1.)
    assert result == {'start': 0., 'end': 1., 'timing': 'estimated', **json.loads(text)}


@pytest.mark.parametrize('template', [
    'Here is the result:\n```json\n%s\n```',
    '```json\n%s\n```\nExtra explanation.',
    '```json\n%s\n```\n```json\n{}\n```',
    '```json\n%s',
    '```python\n%s\n```',
])
def test_profile_does_not_extract_json_from_extra_or_incomplete_content(template):
    with pytest.raises(ValueError):
        parse_window_profile(template % profile_text(), 0., 1.)


@pytest.mark.parametrize('problem', ['missing_field', 'out_of_window', 'malformed_json'])
def test_wrapped_profile_keeps_schema_time_and_syntax_validation(problem):
    payload = json.loads(profile_text())
    if problem == 'missing_field':
        del payload['sources']
    elif problem == 'out_of_window':
        payload['sources'][0]['segments'][0]['end'] = 2.
    text = json.dumps(payload)
    if problem == 'malformed_json':
        text = text[:-1]
    with pytest.raises(ValueError):
        parse_window_profile(f'```json\n{text}\n```', 0., 1.)
