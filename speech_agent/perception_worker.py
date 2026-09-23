"""JSONL entrypoint isolating selected-provider Qwen networking from the project state."""
import json
import os
from pathlib import Path
import sys

protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
sys.stdout = sys.stderr
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_agent.engines.errors import redact_secrets


def main():
    client = None
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            operation = request.get('op')
            if operation not in {'describe', 'transcribe', 'judge', 'judge_generation'}:
                raise ValueError('Unsupported Qwen operation')
            if client is None:
                from speech_agent.perception import QwenPerception
                client = QwenPerception(request['config'])
            result = getattr(client, operation)(**request['arguments'])
            response = {'id': request['id'], 'ok': True, 'result': result}
        except Exception as exc:
            # No traceback: an upstream stack can contain provider-controlled media
            # or credential content. Preserve only a redacted type and message.
            message = redact_secrets(f'{type(exc).__name__}: {exc}', {'qwen': request.get('config', {})})
            response = {'id': request.get('id'), 'ok': False, 'error': message}
        protocol.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + '\n')
        protocol.flush()


if __name__ == '__main__':
    main()
