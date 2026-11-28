"""One-shot local AuK inference check; deliberately outside the agent tool protocol."""
import json
import os
from pathlib import Path
import sys
import traceback


def generate(request):
    from speech_agent.models.auk.runtime import AukRuntime

    runtime = AukRuntime(request['config'])
    result = runtime._generate(request['source_path'], request['instruction'],
                               request['output_dir'], request['seed'])
    result['metadata']['pe'] = {'status': 'not_tested', 'reason': 'offline diagnostic'}
    return result


def main():
    # Native model libraries also write to fd 1; keep them off the JSON response.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from speech_agent.models.errors import redact_secrets

    request = {}
    try:
        request = json.loads(sys.stdin.readline())
        config = request['config']
        repo = Path(config['repo']).resolve()
        sys.path[:0] = [str(repo / 'src'), str(repo)]
        os.environ['HF_HUB_OFFLINE'] = '1' if config.get('offline', True) else '0'
        os.environ['TRANSFORMERS_OFFLINE'] = os.environ['HF_HUB_OFFLINE']
        if config.get('hf_cache'):
            os.environ['HF_HUB_CACHE'] = str(config['hf_cache'])
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        os.environ.setdefault('OMP_NUM_THREADS', '4')
        result = generate(request)
        response = {'id': request['id'], 'ok': True, 'result': result}
    except Exception as exc:
        sys.stderr.write(redact_secrets(traceback.format_exc(), request))
        response = {'id': request.get('id'), 'ok': False,
                    'error': redact_secrets(f'{type(exc).__name__}: {exc}', request)}
    with protocol:
        protocol.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
