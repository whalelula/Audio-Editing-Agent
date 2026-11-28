"""Verify completed evidence transport, without scoring musical accuracy."""
def validate(client, config, source, output):
    import soundfile as sf
    result = client.music_analyze(str(source),
        'Describe audible instruments, vocals, rhythm and changes. State uncertainty.', str(output))
    if (result.get('completion_status') != 'complete' or not result.get('answer')
            or result.get('inputs', [{}])[0].get('coverage_seconds') != sf.info(source).duration):
        raise ValueError('MOSS validation requires complete generation and input coverage')
    return dict(result=result, evidence_checks=dict(generation_complete=True,
        scope='Completed musical observations; not an accuracy score'))
