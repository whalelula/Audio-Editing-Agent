"""JSONL child entry point. Stdout is reserved for protocol, including native libraries."""
import json
import os
from pathlib import Path
import sys
import traceback

# Preserve the protocol descriptor then redirect fd 1, not only Python's stdout.
protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
sys.stdout = sys.stderr
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from speech_agent.engines.errors import redact_secrets


def main():
    engine = sys.argv[1]
    runtime = None
    operations = {'auk': {'edit'}, 'sam': {'separate'}}
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            if request.get('op') not in operations.get(engine, set()):
                raise ValueError('Unsupported operation')
            if runtime is None:
                if engine == 'auk':
                    from speech_agent.engines.runtime import AukRuntime
                    runtime = AukRuntime(request['config'])
                else:
                    from speech_agent.engines.sam_runtime import SamRuntime
                    runtime = SamRuntime(request['config'])
            result = getattr(runtime, request['op'])(request)
            response = {'id': request['id'], 'ok': True, 'result': result}
        except Exception as exc:
            # Sanitize before either sink: upstream exceptions can include credentials
            # in the formatted traceback as well as the final exception message.
            sys.stderr.write(redact_secrets(traceback.format_exc(), request))
            sys.stderr.flush()
            message = redact_secrets(f'{type(exc).__name__}: {exc}', request)
            response = {'id': request.get('id'), 'ok': False, 'error': message}
        protocol.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + '\n')
        protocol.flush()


if __name__ == '__main__':
    main()
