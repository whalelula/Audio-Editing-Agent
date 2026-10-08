"""One local SGLang child, in the owning JSONL worker's process group."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

from speech_agent.models.errors import FatalEngineError
from .checks import asset_checks, validate_config, weight_provenance
from .contracts import audio_inputs, factual_prompt, validate_question

MAX_RESPONSE_BYTES = 1024*1024


def _isolated_cuda_environment(device, environment):
    """Select an inherited logical device while isolating all SGLang children."""
    index = int(device[5:])  # validate_config has checked the explicit index.
    inherited = environment.get('CUDA_VISIBLE_DEVICES')
    if inherited is None:
        selected = str(index)
    else:
        visible = [token.strip() for token in inherited.split(',')]
        patterns = (r'(?:0|[1-9][0-9]*)', r'GPU-[0-9A-Fa-f]+(?:-[0-9A-Fa-f]+)*',
                    r'MIG-(?:[0-9A-Fa-f]+(?:-[0-9A-Fa-f]+)*|GPU-[0-9A-Fa-f]+(?:-[0-9A-Fa-f]+)*/[0-9]+/[0-9]+)')
        kinds = [next((i for i, pattern in enumerate(patterns) if re.fullmatch(pattern, token)), None)
                 for token in visible]
        normalized = [token.lower() for token in visible]
        # CUDA can stop interpreting a mask at an invalid token. Never turn a
        # malformed/aliased list into visibility of an otherwise hidden GPU.
        # Mixed selector forms can alias one device and cannot be resolved here.
        if (None in kinds or len(set(kinds)) != 1 or len(set(normalized)) != len(normalized)
                or any(a != b and (a.startswith(b) or b.startswith(a))
                       for a in normalized for b in normalized if not a.isdecimal())):
            raise ValueError('MOSS inherited CUDA_VISIBLE_DEVICES is disabled, invalid or ambiguous')
        if index >= len(visible):
            raise ValueError(f'MOSS {device} is outside inherited CUDA_VISIBLE_DEVICES')
        selected = visible[index]
    return {**environment, 'CUDA_VISIBLE_DEVICES': selected}


class MossMusicRuntime:
    def __init__(self, config):
        validate_config(config)
        self.config = dict(config)
        self.process = None
        self.failed = False
        self.base = f'http://127.0.0.1:{config.get("internal_port", 28007)}'
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _http(self, path, body=None, *, timeout=None):
        request = urllib.request.Request(self.base+path,
            data=json.dumps(body, allow_nan=False).encode() if body is not None else None,
            headers={'Content-Type':'application/json'})
        with self.opener.open(request, timeout=timeout or self.config.get('timeout', 1800)) as response:
            raw = response.read(MAX_RESPONSE_BYTES+1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError('MOSS response exceeds 1 MiB')
            return json.loads(raw) if raw else None

    def _fatal(self, message, exc=None):
        # Parent receives a fatal protocol flag and kills its entire owned group,
        # including SGLang scheduler children, before admitting another job.
        self.failed = True
        raise FatalEngineError(message) from exc

    def preload(self):
        if self.failed:
            self._fatal('MOSS runtime failed; reload its owning worker')
        if self.process is not None:
            if self.process.poll() is not None:
                self._fatal('Owned MOSS server exited; reload its owning worker')
            return
        if not all(check['ok'] for check in asset_checks(self.config)):
            raise ValueError('Missing, incomplete or conflicting local MOSS checkpoint')
        checkpoint = Path(self.config['checkpoint']).resolve()
        audio_config = dict(json.loads((checkpoint/'config.json').read_text())['audio_config'], conv_chunksize=1)
        port = self.config.get('internal_port', 28007)
        # Never adopt or send a request to another process already on this port.
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(('127.0.0.1', port))
            except OSError as exc:
                raise ValueError('MOSS internal loopback port is already occupied') from exc
        command = [self.config.get('python') or sys.executable, '-m', 'sglang.launch_server',
            '--model-path', str(checkpoint), '--trust-remote-code', '--host', '127.0.0.1',
            '--port', str(port), '--dtype', 'bfloat16', '--tp-size', '1',
            '--context-length', '4096', '--max-running-requests', '1', '--max-total-tokens', '4096',
            '--chunked-prefill-size', '2048', '--mem-fraction-static', '0.8',
            '--disable-cuda-graph', '--disable-piecewise-cuda-graph',
            '--json-model-override-args', json.dumps({'audio_config':audio_config})]
        repo = Path(self.config['repo']).resolve()
        env = dict(_isolated_cuda_environment(self.config.get('device','cuda:0'), os.environ),
            HF_ENDPOINT='https://hf-mirror.com', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            TOKENIZERS_PARALLELISM='false')
        env['PYTHONPATH'] = os.pathsep.join([str(repo/'python'), str(repo), env.get('PYTHONPATH','')])
        env['PATH'] = str(Path(command[0]).parent)+os.pathsep+env.get('PATH','')
        # Do not create a session/group: JsonlWorker owns termination of descendants.
        self.process = subprocess.Popen(command, cwd=repo, env=env, stdout=sys.stderr, stderr=sys.stderr)
        deadline = time.monotonic()+self.config.get('startup_timeout', 300)
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self._fatal('Owned MOSS server exited during readiness')
            try:
                self._http('/health', timeout=min(1, max(.001, deadline-time.monotonic())))
                if self.process.poll() is not None:
                    self._fatal('Owned MOSS server exited during readiness')
                return
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(min(.05, max(0, deadline-time.monotonic())))
        self._fatal('MOSS readiness exceeded startup_timeout')

    def analyze(self, request):
        question = validate_question(request.get('question'))
        inputs = audio_inputs(request.get('source_path'), request.get('reference_path'), check_samples=True)
        self.preload()
        payload = dict(text=factual_prompt(question, len(inputs)==2),
            audio_data=[item['path'] for item in inputs],
            sampling_params=dict(temperature=0.0, max_new_tokens=1024))
        try:
            response = self._http('/generate', payload)
            if self.process.poll() is not None:
                raise ValueError('Owned MOSS server exited during generation')
            if not isinstance(response, dict) or not isinstance(response.get('text'), str) or not response['text'].strip():
                raise ValueError('MOSS response must contain nonempty answer text')
            meta = response.get('meta_info')
            reason = meta.get('finish_reason') if isinstance(meta, dict) else None
            kind = reason.get('type') if isinstance(reason, dict) else None
            if kind not in {'stop', 'length', 'abort'}:
                raise ValueError('MOSS response lacks a supported generation finish reason')
            tokens = meta.get('completion_tokens')
            if type(tokens) is not int or not 0 <= tokens <= 1024:
                raise ValueError('MOSS completion token count is invalid')
        except Exception as exc:
            self._fatal('MOSS generation failed or returned malformed/oversize output', exc)
        complete = kind == 'stop'
        warnings = ['MOSS observations, including instrument counts and tempo, are model estimates; no task-success verdict.',
            'A/B attribution may be incorrect; native ordered inputs do not guarantee reliable musical interpretation.']
        if not complete:
            warnings.append(f'Partial generation: finish_reason={kind}; answer may be incomplete.')
        result = dict(answer=response['text'], completion_status='complete' if complete else 'partial',
            finish_reason=kind, generation_complete=complete, completion_tokens=tokens,
            inputs=inputs, time_origin='excerpt_seconds', model=weight_provenance(self.config, {}),
            parameters=dict(max_new_tokens=1024, temperature=0.0, context_length=4096,
                max_running_requests=1, tensor_parallel_size=1, dtype='bfloat16',
                max_total_tokens=4096, conv_chunksize=1, cuda_graph=False, prompt_enhancement=False,
                audio_order=[v['label'] for v in inputs], question=question), warnings=warnings)
        directory = Path(request['output_dir']).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory/f'moss-analysis-{uuid.uuid4().hex}.json'
        with destination.open('x') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        result['trace_path'] = str(destination)
        return result

    def close(self):
        # Direct use cleanup. Production cancels the containing process group.
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill();self.process.wait(timeout=10)
            else:self.process.wait()
            self.process = None
