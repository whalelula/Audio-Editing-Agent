"""Exercise persistent native dsh sessions against a local, keyless model fixture."""
import json
import os
import queue
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from speech_agent.configuration.loader import load_config
from speech_agent.dsh.conversation import Conversation
from speech_agent.execution.catalogue import described_tools


def test_close_dead_child_discards_buffered_stdin_and_clears_connection(tmp_path):
    import subprocess
    import sys
    process = subprocess.Popen([sys.executable, '-c', 'pass'], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True)
    process.wait(timeout=5)
    process.stdin.write('buffered shutdown after the child has exited')
    conversation = Conversation({}, tmp_path, 'dead-pipe', 'http://localhost:1', 'token')
    conversation._process = process
    conversation._started = True
    conversation.close()
    assert process.stdin.closed and process.stdout.closed
    assert conversation._process is None and conversation._started is False


def test_cancel_in_same_input_chunk_does_not_start_a_late_turn(tmp_path, monkeypatch):
    seen = []
    release = threading.Event()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(described_tools(config)).encode())
        def do_POST(self):
            seen.append(self.rfile.read(int(self.headers['Content-Length'])))
            release.wait(3)
            self.send_response(500)
            self.end_headers()
        def log_message(self, *_): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = f'http://127.0.0.1:{server.server_port}'
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-key')
    config = load_config()
    config['dsh']['base_url'] = endpoint + '/v1'
    config['dsh']['timeout_seconds'] = 15
    conversation = Conversation(config, tmp_path, 'session-early-cancel', endpoint, 'fixture-token')
    try:
        conversation.start()
        assert os.getpgid(conversation._process.pid) == conversation._process.pid
        # Put both commands in the same Node readline input chunk, before the
        # first prompt's asynchronous setup can finish.
        with conversation._lock:
            prompt_queue, cancel_queue = queue.Queue(), queue.Queue()
            conversation._pending[900] = prompt_queue
            conversation._pending[901] = cancel_queue
            conversation._process.stdin.write(
                json.dumps({'id': 900, 'op': 'prompt', 'root_id': conversation.session_id, 'generation': conversation.generation, 'task': 'Do not execute after cancellation'}) + '\n'
                + json.dumps({'id': 901, 'op': 'cancel', 'root_id': conversation.session_id, 'generation': conversation.generation}) + '\n')
            conversation._process.stdin.flush()
        assert conversation._receive(901, cancel_queue)['status'] == 'idle'
        assert conversation.status()['status'] == 'idle'
        result = conversation._receive(900, prompt_queue)
        assert result['returncode'] != 0
        assert not seen
    finally:
        release.set()
        conversation.close()
        server.shutdown()
        server.server_close()


def test_native_turns_resume_and_fork(tmp_path, monkeypatch):
    import pytest
    from speech_agent.dsh.conversation import ConversationError
    from messages_fixture import response_bytes
    seen = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps(described_tools(config)).encode())
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            body = response_bytes(f'Reply {len(seen)}.', len(seen))
            self.send_response(200); self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self,*_): pass
    server = ThreadingHTTPServer(('127.0.0.1',0), Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    endpoint = f'http://127.0.0.1:{server.server_port}'
    monkeypatch.setenv('DEEPSEEK_API_KEY','fixture-key')
    config = load_config()
    config['dsh']['base_url'] = endpoint
    config['dsh']['timeout_seconds'] = 20
    config['_dsh_session'] = {key: str(tmp_path/key) for key in ('home','store','cwd')}
    try:
        with Conversation(config,tmp_path/'parent','session-parent',endpoint,'fixture-token') as parent:
            with pytest.raises(ConversationError,match='completed'):
                parent.fork()
            events=[]
            assert parent.run('First user turn',on_event=events.append)['final_response']=='Reply 1.'
            assert parent.run('Second user turn')['final_response']=='Reply 2.'
            child_id=parent.fork()['session_id']
            assert child_id.startswith('session-') and child_id != parent.session_id
            with pytest.raises(ConversationError,match='binding'):
                parent._request('prompt',root_id=child_id,task='Unbound child must never execute')
            assert len(seen)==2
            assert any(e['type']=='turn/end' for e in events)
        with Conversation(config,tmp_path/'parent','session-parent',endpoint,'fixture-token') as resumed:
            assert resumed.run('Third user turn')['final_response']=='Reply 3.'
        with Conversation(config,tmp_path/'child',child_id,endpoint,'fixture-token') as child:
            assert child.run('Child turn')['final_response']=='Reply 4.'
        assert 'First user turn' in json.dumps(seen[-1])
        assert 'Second user turn' in json.dumps(seen[-1])
        assert 'Third user turn' not in json.dumps(seen[-1])
        assert seen[0]['model']=='deepseek-flash'
        assert seen[0]['max_tokens']==config['dsh']['max_tokens']
        assert {'playing_inspect','todo_write','skill'} <= {t['name'] for t in seen[0]['tools']}
    finally:
        server.shutdown(); server.server_close()


def test_cancel_and_crash_resume_wait_for_explicit_prompt(tmp_path, monkeypatch):
    started = {1: threading.Event(), 3: threading.Event()}
    release = {1: threading.Event(), 3: threading.Event()}
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(described_tools(config)).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            seen.append(len(seen) + 1)
            number = seen[-1]
            if number in started:
                started[number].set()
                release[number].wait(20)
            answer = f'Reply {number}.'
            from messages_fixture import response_bytes
            body = response_bytes(answer, number)
            try:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = f'http://127.0.0.1:{server.server_port}'
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fixture-key')
    config = load_config()
    config['dsh']['base_url'] = endpoint + '/v1'
    config['dsh']['timeout_seconds'] = 45
    conversation = Conversation(config, tmp_path, 'session-interrupted', endpoint, 'fixture-token')
    try:
        conversation.start()
        def capture(task, output):
            try:
                output.append(conversation.run(task))
            except Exception as exc:
                output.append(exc)
        output = []
        runner = threading.Thread(target=capture, args=('Cancel this turn', output))
        runner.start()
        assert started[1].wait(15)
        assert conversation.cancel()['status'] == 'idle'
        runner.join(15)
        assert not runner.is_alive()
        assert not isinstance(output[0], Exception), output[0]
        assert output[0]['returncode'] != 0
        release[1].set()
        assert conversation.run('Fresh turn')['final_response'] == 'Reply 2.'

        crashed = []
        runner = threading.Thread(target=capture, args=('Crash this turn', crashed))
        runner.start()
        assert started[3].wait(15)
        assert conversation._process is not None
        conversation._process.kill()
        runner.join(15)
        assert not runner.is_alive()
        assert isinstance(crashed[0], Exception) or crashed[0]['returncode'] != 0
        conversation.close()
        release[3].set()

        resumed = Conversation(config, tmp_path, 'session-interrupted', endpoint, 'fixture-token')
        try:
            assert resumed.start()['resumed'] is True
            assert seen == [1, 2, 3]
            assert resumed.status()['status'] == 'idle'
            assert resumed.run('Only this prompt should run')['final_response'] == 'Reply 4.'
            assert seen == [1, 2, 3, 4]
        finally:
            resumed.close()
    finally:
        release[1].set()
        release[3].set()
        conversation.close()
        server.shutdown()
        server.server_close()
