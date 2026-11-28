"""PE validates structured output without inventing controls or leaking credentials."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from speech_agent.models.errors import InvalidModelRequest


@pytest.fixture
def api(monkeypatch):
    state = {'requests': [], 'status': 200, 'content': {
        'supported': True, 'prompt': 'TrackType: Instrument, gentle solo piano.',
        'reason': ''}}
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state['requests'].append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            content = state['content']
            body = {'choices': [{'message': {'content': json.dumps(content) if isinstance(content, dict) else content}}],
                    'model': 'deepseek-test', 'usage': {'prompt_tokens': 25, 'completion_tokens': 10, 'total_tokens': 35}}
            self.send_response(state['status']); self.end_headers()
            self.wfile.write(json.dumps(body).encode())
        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    monkeypatch.setenv('STABLE_TEST_KEY', 'never-store-this-key')
    state['config'] = {'base_url': f'http://127.0.0.1:{server.server_port}/v1',
                       'api_key_env': 'STABLE_TEST_KEY', 'model': 'deepseek-test', 'timeout': 3}
    yield state
    server.shutdown(); thread.join(); server.server_close()


def enhance(api, **kwargs):
    from speech_agent.models.stable_audio.pe import StablePromptEnhancer
    rules = Path(__file__).parents[1] / 'resources/prompts/stable_audio_pe.json'
    return StablePromptEnhancer(rules, api['config']).enhance({
        'instruction': '生成轻柔的钢琴独奏', 'operation': 'text_to_audio',
        'target_duration': 8, 'seed': 0, **kwargs})


def test_pe_preserves_instruction_controls_and_records_prompt(api):
    result = enhance(api, operation='inpaint', regions=[{'start': 1, 'end': 2}],
                     source_description='Solo piano', source_path='/private/source.wav')
    assert result['prompt'] == 'TrackType: Instrument, gentle solo piano.'
    assert 'modalities' not in result and 'modalities' not in result['metadata']
    assert result['metadata']['instruction'] == '生成轻柔的钢琴独奏'
    assert result['metadata']['prompt'] == result['prompt']
    assert result['metadata']['usage']['total_tokens'] == 35
    request = api['requests'][0]
    assert request['response_format'] == {'type': 'json_object'}
    context = json.loads(request['messages'][1]['content'])
    assert context['regions'] == [{'start': 1, 'end': 2}]
    assert context['operation'] == 'inpaint' and context['target_duration'] == 8
    assert context['source_description'] == 'Solo piano'
    assert '/private/source.wav' not in json.dumps(request)
    assert 'never-store-this-key' not in json.dumps(result)


@pytest.mark.parametrize('content', [
    {'supported': False, 'prompt': None, 'reason': 'Precise speech is unsupported'},
    {'supported': False, 'prompt': None, 'reason': 'Missing source description'},
    {'supported': True, 'prompt': '', 'reason': ''},
    {'supported': True, 'prompt': None, 'reason': ''},
    {'supported': 'true', 'prompt': 'Piano', 'reason': ''},
    {'supported': True, 'prompt': 'Piano', 'reason': '', 'target_duration': 20},
    '```json\n{}\n```', 'not JSON',
])
def test_pe_rejects_unsupported_or_malformed_output_without_fallback(api, content):
    api['content'] = content
    with pytest.raises(InvalidModelRequest): enhance(api)
    assert len(api['requests']) == 1


def test_pe_http_failure_does_not_retry_or_fallback(api):
    api['status'] = 503
    with pytest.raises(RuntimeError, match='PE request failed'): enhance(api)
    assert len(api['requests']) == 1


def test_pe_missing_key_fails_before_network(api, monkeypatch):
    monkeypatch.delenv('STABLE_TEST_KEY')
    with pytest.raises(ValueError, match='credential'): enhance(api)
    assert not api['requests']
