from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import tempfile
import threading
import time
import uuid


class EngineError(RuntimeError):
    pass


class EngineTimeout(EngineError):
    pass


class JsonlWorker:
    """One serialized, persistent process. Timeout kills it; never retries inference."""

    def __init__(self, command, *, timeout=1800, log_path=None, cwd=None, env=None,
                 cleanup_timeout=30):
        self.command = [str(x) for x in command]
        self.timeout = float(timeout)
        self.cleanup_timeout = float(cleanup_timeout)
        if not math.isfinite(self.cleanup_timeout) or self.cleanup_timeout <= 0:
            raise ValueError('cleanup_timeout must be positive and finite')
        self.log_path = Path(log_path or Path(tempfile.gettempdir()) / f'speech-worker-{uuid.uuid4().hex}.log')
        self.cwd = cwd
        self.env = env
        self.process = None
        self._cleanup_process = None
        self._log = None
        self._lock = threading.RLock()
        self._process_lock = threading.RLock()
        self._cancel_epoch = 0
        self._queue = queue.Queue()

    def _start(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open('ab')
        self._queue = queue.Queue()
        try:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                text=True, encoding='utf-8', bufsize=1, cwd=self.cwd, env=self.env,
                start_new_session=True,
            )
        except Exception:
            self._log.close()
            self._log = None
            raise
        threading.Thread(target=self._read, args=(self.process.stdout, self._queue), daemon=True).start()

    @staticmethod
    def _read(stream, destination):
        try:
            for line in stream:
                destination.put(line)
        finally:
            destination.put(None)

    def request(self, payload, *, cancellation=None):
        # Serialize requests, but never hold this lock in cancellation: a model may
        # take minutes. A separate short-lived lock protects process identity.
        with self._process_lock:
            epoch = self._cancel_epoch
        with self._lock:
            with self._process_lock:
                if self._cleanup_process is not None:
                    raise EngineError('Owned worker cleanup incomplete; close it successfully before reload')
                if cancellation is not None and cancellation.is_set():
                    raise EngineError('Engine request was cancelled before execution')
                if epoch != self._cancel_epoch:
                    raise EngineError('Engine request was cancelled while queued')
                if self.process is None or self.process.poll() is not None:
                    self.close()
                    self._start()
                process, replies = self.process, self._queue
            request_id = uuid.uuid4().hex
            try:
                process.stdin.write(json.dumps({**payload, 'id': request_id}, ensure_ascii=False) + '\n')
                process.stdin.flush()
                line = replies.get(timeout=self.timeout)
            except queue.Empty as exc:
                self.close()
                raise EngineTimeout(f'Engine exceeded {self.timeout:g}s; log: {self.log_path}') from exc
            except (BrokenPipeError, OSError, ValueError) as exc:
                self.close()
                raise EngineError(f'Engine exited or was cancelled; log: {self.log_path}') from exc
            with self._process_lock:
                cancelled = self.process is not process
            if cancelled or line is None:
                self.close()
                raise EngineError(f'Engine exited or was cancelled without response; log: {self.log_path}')
            try:
                response = json.loads(line)
                if response.get('id') != request_id:
                    raise ValueError('response ID mismatch')
            except (ValueError, TypeError) as exc:
                self.close()
                raise EngineError(f'Invalid engine protocol; log: {self.log_path}') from exc
            if not response.get('ok'):
                if response.get('fatal'):
                    self.close()
                raise EngineError(str(response.get('error', 'Engine operation failed')))
            with self._process_lock:
                if self.process is not process:
                    raise EngineError('Engine request was cancelled before completion')
                return response['result']

    def cancel(self):
        """Interrupt in-flight inference without waiting for the request lock."""
        with self._process_lock:
            process = self.process or self._cleanup_process
            self.process = None
            if process is not None:
                self._cancel_epoch += 1
                self._cleanup_process = process
                deadline = time.monotonic()+self.cleanup_timeout
                # The owned leader may have exited while descendants still live.
                # Only signal this exact worker's group, never the caller's group.
                if process.pid != os.getpgrp():
                    group_killed = False
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=min(1, self.cleanup_timeout))
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        group_killed = True
                        # Large model allocations can take seconds to release even
                        # after SIGKILL. Reaping is separate from the 1s grace period.
                        try:
                            process.wait(timeout=max(.001, deadline-time.monotonic()))
                        except subprocess.TimeoutExpired as exc:
                            raise EngineTimeout('Owned worker cleanup exceeded its time budget; reload blocked') from exc
                    except ProcessLookupError:
                        try:
                            process.wait(timeout=max(.001, deadline-time.monotonic()))
                        except subprocess.TimeoutExpired as exc:
                            raise EngineTimeout('Owned worker cleanup exceeded its time budget; reload blocked') from exc
                    finally:
                        # An exited leader does not prove its scheduler children
                        # exited. Finish termination of this owned group as well.
                        if not group_killed:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                    # SIGKILL only queues termination. Confirm scheduler children
                    # have stopped before releasing admission to a new worker.
                    self._wait_group_exit(process.pid, deadline)
                self._cleanup_process = None
                # Killed child closes stdout, wakes the reader and the waiting request.
                # Identity is cleared before waiting so an already queued result cannot
                # report a cancelled operation as successful.
                for stream in (process.stdin, process.stdout):
                    if stream:
                        stream.close()
            if self._log:
                self._log.close()
                self._log = None

    @staticmethod
    def _wait_group_exit(pgid, deadline):
        """Read only the original owned PGID; zombies no longer own GPU resources."""
        while True:
            live = []
            for entry in Path('/proc').iterdir():
                if not entry.name.isdecimal():
                    continue
                try:
                    fields = (entry/'stat').read_text().rsplit(')', 1)[1].split()
                    if int(fields[2]) == pgid and fields[0] != 'Z':
                        live.append(int(entry.name))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
            if not live:
                return
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise EngineTimeout('Owned worker group cleanup exceeded its time budget; reload blocked')
            time.sleep(min(.01, remaining))

    def close(self):
        self.cancel()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class EngineManager:
    def __init__(self, config: dict):
        self.config = config
        self.workers = {}
        self._lock = threading.RLock()
        self._cancelled = threading.Event()
        from speech_agent.models.lifecycle import OnDemandModelServices
        self._on_demand = OnDemandModelServices(config)
        self._queued_engines = self._on_demand.allowed if (config.get('_queue_on_demand') or os.environ.get('SPEECH_AGENT_QUEUE_ON_DEMAND') == '1') else ()

    def _worker(self, engine):
        with self._lock:
            if self._cancelled.is_set():
                raise EngineError('Engine manager was cancelled; create a new manager for a new task')
        if engine not in self._queued_engines:
            self._on_demand.activate(engine)
        with self._lock:
            if self._cancelled.is_set():
                self._on_demand.close()
                raise EngineError('Engine manager was cancelled; create a new manager for a new task')
            if engine not in self.workers:
                from speech_agent.models.remote import RemoteWorker
                self.workers[engine] = RemoteWorker(self.config, engine)
            return self.workers[engine]

    def _request(self, engine, payload):
        if engine not in self._queued_engines:
            return self._worker(engine).request(payload)
        from speech_agent.models.lifecycle import queued_model_service
        with queued_model_service(self.config, engine, self._cancelled):
            return self._worker(engine).request(payload, cancelled=self._cancelled)

    @staticmethod
    def _validate(source_path, text, output_dir, *, allow_no_source=False):
        source = Path(source_path).expanduser().resolve() if source_path is not None else None
        if source is None and not allow_no_source:
            raise ValueError('Source audio is required')
        if source is not None and not source.is_file():
            raise FileNotFoundError(source)
        if not isinstance(text, str) or not text.strip():
            raise ValueError('instruction/description must not be empty')
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        return str(source) if source is not None else None, str(output)

    def separate(self, source_path: str, description: str, output_dir: str, seed: int = 0) -> dict:
        source, output = self._validate(source_path, description, output_dir)
        return self._request('sam', {
            'op': 'separate', 'source_path': source,
            'description': description, 'output_dir': output, 'seed': int(seed),
        })

    def edit(self, source_path: str | None, instruction: str, output_dir: str, seed: int = 0,
             transcript: str | None = None, *, operation='edit', target_duration=None) -> dict:
        if operation not in {'edit','instruct_tts','zero_shot_tts'}:
            raise ValueError('Unsupported AuK input role')
        if operation=='instruct_tts' and source_path is not None:
            raise ValueError('instruct_tts must not contain source audio')
        if target_duration is not None and (isinstance(target_duration,bool) or
                not math.isfinite(target_duration) or target_duration<=0):
            raise ValueError('target_duration must be positive and finite')
        source, output = self._validate(source_path, instruction, output_dir, allow_no_source=operation=='instruct_tts')
        if source is not None and (not isinstance(transcript, str) or not transcript.strip()):
            raise ValueError('edit requires a nonempty transcript from the selected Qwen backend')
        from speech_agent.perception.config import qwen_identity
        asr_backend=qwen_identity(self.config.get('qwen',{}))
        return self._request('auk', {
            'op': 'edit',
            'source_path': source, 'instruction': instruction, 'output_dir': output,
            'seed': int(seed), 'transcript': transcript, 'operation': operation, 'target_duration': target_duration,
            'asr_backend': asr_backend,
        })

    def stable_audio(self,source_path,instruction,output_dir,*,operation,target_duration,
                     strength=None,regions=None,source_description=None,seed=0):
        import soundfile as sf
        from speech_agent.models.stable_audio.contracts import validate_operation
        source,output=self._validate(source_path,instruction,output_dir,allow_no_source=operation=='text_to_audio')
        duration=validate_operation(operation,sf.info(source).duration if source else None,
                                    target_duration,strength,regions)
        return self._request('stable_audio', {
            'op':'generate','source_path':source,
            'instruction':instruction,'output_dir':output,'operation':operation,
            'target_duration':duration,'strength':strength,'regions':regions,
            'source_description':source_description,'seed':seed,
        })

    def ace_step(self,source_path,instruction,output_dir,*,operation,seed=0,**arguments):
        """Send a validated ACE job to the existing persistent service."""
        import soundfile as sf
        from speech_agent.models.ace_step.contracts import validate_operation
        source,output=self._validate(source_path,instruction,output_dir,allow_no_source=operation=='text2music')
        validate_operation(operation,sf.info(source).duration if source else None,**arguments)
        reference=arguments.get('reference_audio_path')
        if reference is not None and not Path(reference).is_file():
            raise FileNotFoundError(reference)
        return self._request('ace_step', {
            'op':'generate','source_path':source,
            'instruction':instruction,'output_dir':output,'operation':operation,'seed':seed,**arguments,
        })

    def yue2_generate(self, instruction: str, output_dir: str, *,
                      operation='generate', style=None, lyrics=None, cot=None,
                      abc=None, instrumental=None, source_description=None,
                      cfg_scale=None, semantic_temperature=None,
                      auto_transcribed_abc=False, seed=831001) -> dict:
        from speech_agent.models.yue2.contracts import validate_pe_input
        parameters = validate_pe_input(
            instruction, operation=operation, style=style, lyrics=lyrics,
            cot=cot, abc=abc, instrumental=instrumental,
            source_description=source_description, cfg_scale=cfg_scale,
            seed=seed, semantic_temperature=semantic_temperature)
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in parameters.items() if v is not None}
        if auto_transcribed_abc:
            payload['auto_transcribed_abc'] = True
        return self._request('yue2', {
            'op': 'generate', 'output_dir': str(output), **payload,
        })

    def sheetsage2_transcribe(self, source_path: str, output_dir: str, *,
                              melody_only=False, preset='default', max_seconds=None) -> dict:
        from speech_agent.models.sheetsage2.contracts import validate_request
        parameters = validate_request(
            melody_only=melody_only, preset=preset, max_seconds=max_seconds)
        source = Path(source_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        return self._request('sheetsage2', {
            'op': 'transcribe', 'source_path': str(source),
            'output_dir': str(output), **parameters,
        })

    def moss_transcribe(self, source_path: str, output_dir: str) -> dict:
        return self._request('moss_transcribe', {
            'op': 'transcribe', 'source_path': str(Path(source_path).resolve()),
            'output_dir': str(Path(output_dir).resolve()),
        })

    def music_transcribe(self, source_path: str, output_dir: str,
                         instruments: list[str] | None = None) -> dict:
        """Analyze a materialized <=30s excerpt; all returned times are local."""
        import soundfile as sf
        from speech_agent.models.muscriptor.contracts import validate_request
        source = Path(source_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        info = sf.info(source)
        instruments = validate_request(info.frames/info.samplerate, instruments)
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        return self._request('muscriptor', dict(op='transcribe',
            source_path=str(source), output_dir=str(output), instruments=instruments))

    def music_analyze(self, source_path: str, question: str, output_dir: str,
                      reference_path: str | None = None) -> dict:
        from speech_agent.models.moss_music.contracts import audio_inputs, validate_question
        question = validate_question(question)
        inputs = audio_inputs(source_path, reference_path, check_samples=True)
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        return self._request('moss_music', dict(op='analyze',
            source_path=inputs[0]['path'], question=question, output_dir=str(output),
            reference_path=inputs[1]['path'] if len(inputs)==2 else None))

    def cancel(self):
        # Terminal task cancellation also prevents a delayed transcription request
        # from starting a new GPU worker after shutdown began.
        with self._lock:
            self._cancelled.set()
            workers = list(self.workers.values())
        for worker in workers:
            worker.cancel()
        self._on_demand.close()

    def close(self):
        # Disconnect persistent services and release any task-owned deferred model.
        with self._lock:
            if self._queued_engines:
                self._cancelled.set()
            workers = list(self.workers.values())
            self.workers.clear()
        for worker in workers:
            worker.close()
        self._on_demand.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
