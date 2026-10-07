"""Invalid controls must fail before the external PE or GPU sees a request."""
import pytest


def validate(operation, source=None, **kwargs):
    from speech_agent.models.ace_step.contracts import validate_operation
    return validate_operation(operation, source, **kwargs)


def test_generation_keeps_explicit_music_controls():
    result = validate('text2music', target_duration=600, lyrics='[Verse]\nHello',
                      instrumental=False, bpm=120, keyscale='C major', timesignature='4', vocal_language='en')
    assert result['target_duration'] == 600
    assert result['lyrics'] == '[Verse]\nHello'
    assert result['bpm'] == 120


@pytest.mark.parametrize('operation,options,duration', [
    ('cover', {}, 3), ('cover-nofsq', {'strength': .3}, 3),
    ('extract', {'track_name': 'vocals'}, 3),
    ('complete', {'track_classes': ['bass', 'drums']}, 3),
    ('repaint', {'start': .5, 'end': 2}, 3),
    ('repaint', {'start': -2, 'end': 0}, 5),
    ('repaint', {'start': 3, 'end': 8}, 8),
    ('lego', {'start': -2, 'end': 8, 'track_name': 'guitar'}, 10),
    ('flow_edit', {'source_description': 'piano', 'flow_conditioning': 'text2music'}, 3),
    ('flow_edit', {'source_description': 'piano', 'flow_conditioning': 'cover-nofsq'}, 3),
])
def test_official_edit_roles_and_outpainting(operation, options, duration):
    assert validate(operation, 3, **options)['target_duration'] == duration


@pytest.mark.parametrize('operation,source,options', [
    ('text2music', None, {'target_duration': 601}),
    ('text2music', None, {'target_duration': float('nan')}),
    ('text2music', None, {'target_duration': 9}),
    ('text2music', 3, {'target_duration': 10}),
    ('cover', None, {}), ('cover', 601, {}),
    ('cover', 3, {'target_duration': 3}), ('cover', 3, {'strength': True}),
    ('cover', 3, {'start': 0}), ('complete', 3, {'track_classes': ['piano']}),
    ('extract', 3, {}), ('extract', 3, {'track_name': 'all'}),
    ('repaint', 3, {'start': -300, 'end': 301}),
    ('repaint', 3, {'start': 2, 'end': 1}),
    ('repaint', 3, {'start': 0, 'end': 2, 'strength': .5}),
    ('flow_edit', 3, {}), ('flow_edit', 3, {'source_description': '  '}),
    ('flow_edit', 3, {'source_description': 'piano', 'strength': .5}),
    ('cover', 3, {'source_lyrics': 'words'}),
    ('text2music', None, {'target_duration': 10, 'bpm': 301}),
    ('text2music', None, {'target_duration': 10, 'keyscale': 'H major'}),
    ('text2music', None, {'target_duration': 10, 'timesignature': '4/4'}),
    ('text2music', None, {'target_duration': 10, 'instrumental': 'yes'}),
    ('text2music', None, {'target_duration': 10, 'unknown': 1}),
])
def test_no_silent_clamps_or_ignored_controls(operation, source, options):
    with pytest.raises(ValueError):
        validate(operation, source, **options)


def test_lego_omitted_region_defaults_to_whole_source():
    result = validate('lego', 3, track_name='guitar')
    assert result['start'] == 0 and result['end'] == 3
    with pytest.raises(ValueError): validate('lego', 3, track_name='guitar', start=0)


def test_instrumental_and_vocal_lyrics_are_not_silently_combined():
    with pytest.raises(ValueError, match='instrumental'):
        validate('text2music', target_duration=10, instrumental=True, lyrics='Sing this')
    assert validate('text2music', target_duration=10, instrumental=True, lyrics='[Instrumental]')['lyrics'] == '[Instrumental]'


@pytest.mark.parametrize('operation,source,arguments', [
    ([], 3, {}), ('extract', 3, {'track_name': []}),
    ('flow_edit', 3, {'source_description': 'piano', 'flow_conditioning': []}),
])
def test_malformed_choice_types_raise_value_error(operation, source, arguments):
    with pytest.raises(ValueError): validate(operation, source, **arguments)
