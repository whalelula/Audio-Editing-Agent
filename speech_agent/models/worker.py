"""JSONL child entry point. Stdout is reserved for protocol, including native libraries."""
import json
import os
from pathlib import Path
import sys
import traceback

if not __package__:
    # Script startup puts models/ first. Replace it, rather than retaining a
    # directory whose auk/ package can shadow the installed upstream auk package.
    sys.path[0] = str(Path(__file__).resolve().parents[2])
from speech_agent.models.errors import FatalEngineError, InvalidModelOutput, InvalidModelRequest, redact_secrets
from speech_agent.models.registry import get_model, implementation


def execute_request(engine, request, runtime=None):
    spec = get_model(engine)
    if request.get('op') not in {'load', spec.operation}:
        raise ValueError('Unsupported operation')
    if runtime is None:
        runtime = implementation(spec.runtime)(request['config'])
    if request['op'] == 'load':
        if hasattr(runtime, 'preload'):
            runtime.preload()
        result = {'loaded': True}
    else:
        result = getattr(runtime, spec.operation)(request)
    return runtime, result


def main():
    # Redirect the OS descriptor as well as Python stdout before native imports.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1, encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    engine = sys.argv[1]
    runtime = None
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            runtime, result = execute_request(engine, request, runtime)
            response = {'id': request['id'], 'ok': True, 'result': result}
        except Exception as exc:
            # Sanitize before either sink: upstream exceptions can include credentials
            # in the formatted traceback as well as the final exception message.
            sys.stderr.write(redact_secrets(traceback.format_exc(), request))
            sys.stderr.flush()
            message = redact_secrets(f'{type(exc).__name__}: {exc}', request)
            response = {'id': request.get('id'), 'ok': False, 'error': message}
            if isinstance(exc, FatalEngineError):
                response['fatal'] = True
            elif isinstance(exc, (InvalidModelOutput, InvalidModelRequest)):
                # The deployed host uses this flag for a failed job with a reusable worker.
                response['invalid_output'] = True
        protocol.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + '\n')
        protocol.flush()


if __name__ == '__main__':
    main()
