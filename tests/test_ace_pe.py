"""Exercise PE's real JSON HTTP boundary without network credentials or inference."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import pytest

from speech_agent.models.errors import InvalidModelRequest


@pytest.fixture
def api(monkeypatch):
    state = {'requests': [], 'status': 200, 'content': {
        'supported': True, 'reason': '', 'caption': 'Gentle solo piano', 'lyrics': '',
        'instrumental': True, 'bpm': 90, 'keyscale': 'C major', 'timesignature': '4',
        'vocal_language': 'unknown', 'source_caption': '', 'lyrics_change_requested': False}}
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state['requests'].append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            body = {'choices': [{'message': {'content': json.dumps(state['content'])}}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30}}
            self.send_response(state['status']); self.end_headers()
            self.wfile.write(json.dumps(body).encode())
        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    monkeypatch.setenv('ACE_TEST_KEY', 'private-test-key')
    state['config'] = {'base_url': f'http://127.0.0.1:{server.server_port}/v1', 'api_key_env': 'ACE_TEST_KEY',
                       'model': 'deepseek-test', 'timeout': 3}
    yield state
    server.shutdown(); thread.join(); server.server_close()


def enhance(api, **kwargs):
    from speech_agent.models.ace_step.pe import AcePromptEnhancer
    return AcePromptEnhancer(Path(__file__).parents[1] / 'resources/prompts/ace_step_pe.json', api['config']).enhance({
        'instruction': '轻柔钢琴', 'operation': 'text2music', 'target_duration': 30, 'seed': 7, **kwargs})


def test_explicit_lyrics_and_metadata_override_pe_and_usage_is_recorded(api):
    result = enhance(api, lyrics='Hello\nworld', instrumental=False, bpm=123, keyscale='D minor',
                     timesignature='3', vocal_language='en', source_path='/private/source.wav')
    assert result['lyrics'] == 'Hello\nworld'
    assert result['instrumental'] is False
    assert result['bpm'] == 123 and result['keyscale'] == 'D minor'
    assert result['timesignature'] == '3' and result['vocal_language'] == 'en'
    assert result['metadata']['usage']['total_tokens'] == 30
    payload = api['requests'][0]
    assert payload['response_format'] == {'type': 'json_object'}
    assert '/private/source.wav' not in json.dumps(payload)
    assert 'private-test-key' not in json.dumps(result)
    context = json.loads(payload['messages'][1]['content'])
    assert context['target_duration'] == 30 and context['lyrics'] == 'Hello\nworld'


def test_authorized_lyric_change_and_missing_lyric_composition(api):
    api['content'].update(lyrics='New chorus', instrumental=False, lyrics_change_requested=True)
    assert enhance(api, instruction='Rewrite these lyrics', lyrics='Old chorus')['lyrics'] == 'New chorus'
    assert enhance(api, instruction='Write a song')['lyrics'] == 'New chorus'


def test_flow_source_is_never_invented_or_rewritten(api):
    api['content']['source_caption'] = 'Invented orchestral source'
    result = enhance(api, operation='flow_edit', source_description='dry piano', source_lyrics='original')
    assert result['source_caption'] == 'dry piano'


@pytest.mark.parametrize('patch', [
    {'supported': False, 'reason': 'missing context'}, {'caption': ''}, {'supported': 'yes'},
    {'bpm': 999}, {'instrumental': 'yes'}, {'operation': 'cover'}, {'lyrics_change_requested': 'yes'},
])
def test_malformed_or_unsupported_pe_fails_without_fallback(api, patch):
    api['content'].update(patch)
    with pytest.raises(InvalidModelRequest): enhance(api)


def test_missing_credential_and_http_failure_are_visible(api, monkeypatch):
    monkeypatch.delenv('ACE_TEST_KEY')
    with pytest.raises(ValueError, match='credential'): enhance(api)
    assert not api['requests']
    monkeypatch.setenv('ACE_TEST_KEY', 'private-test-key')
    api['status'] = 503
    with pytest.raises(RuntimeError, match='HTTP 503'): enhance(api)


def test_explicit_instrumental_rejects_unrequested_pe_vocal_lyrics(api):
    api['content'].update(instrumental=False, lyrics='Unrequested vocal lyric')
    with pytest.raises(ValueError, match='instrumental'):
        enhance(api, instrumental=True)


def test_preserved_user_lyrics_reject_pe_instrumental_conflict(api):
    # PE returned a valid instrumental object; preserving user lyrics makes it contradictory.
    with pytest.raises(ValueError, match='instrumental'):
        enhance(api, lyrics='Keep these exact words')
