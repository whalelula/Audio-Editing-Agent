"""Shared judge interfaces, prompt helpers, response parsing, and persistent subprocess client."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Protocol, Sequence

from evaluation.v1.mmae import SYSTEM_PROMPT, USER_PREFIX


def format_choices(choices: Sequence[str]) -> str:
    return "\n".join(f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices))


def build_user_prompt(question: str, choices: Sequence[str]) -> str:
    return f"{USER_PREFIX}\n\nQuestion:\n{question}\n\nChoices:\n{format_choices(choices)}"


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
_CHOICE_FIELD_RE = re.compile(r'"choice"\s*:\s*"([A-Za-z])"', flags=re.IGNORECASE)
_REASON_FIELD_RE = re.compile(r'"reason"\s*:\s*"((?:[^"\\]|\\.)*)"', flags=re.DOTALL)
_LEADING_ANSWER_RE = re.compile(
    r"(?:final\s+choice|final\s+answer|answer|choice)\s*[:：]\s*\(?([A-Za-z])\)?\b",
    flags=re.IGNORECASE,
)


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
        pos = max(end, idx + 1)
    return found


def parse_judge_response(text: str) -> dict[str, Any]:
    """Parse structured JSON response {"reason": ..., "choice": ...} robustly."""
    if not isinstance(text, str):
        return {"choice": None, "reason": ""}

    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    candidates = [cleaned]
    for fence_match in _CODE_FENCE_RE.finditer(cleaned):
        candidates.append(fence_match.group(1).strip())

    # 1. Exact JSON object
    for cand in candidates:
        try:
            val = json.loads(cand)
            if isinstance(val, dict) and ("choice" in val or "answer" in val):
                choice = val.get("choice") if "choice" in val else val.get("answer")
                return {
                    "choice": str(choice).strip().upper() if choice is not None else None,
                    "reason": str(val.get("reason") or ""),
                }
        except json.JSONDecodeError:
            pass

    # 2. Scan embedded JSON objects (prefer the last one containing "choice")
    for cand in reversed(candidates):
        objs = _extract_json_objects(cand)
        for obj in reversed(objs):
            if "choice" in obj or "answer" in obj:
                choice = obj.get("choice") if "choice" in obj else obj.get("answer")
                return {
                    "choice": str(choice).strip().upper() if choice is not None else None,
                    "reason": str(obj.get("reason") or ""),
                }

    # 3. Fallback regex on malformed JSON (e.g. unescaped quotes in reason)
    choice_matches = list(_CHOICE_FIELD_RE.finditer(cleaned))
    if choice_matches:
        choice = choice_matches[-1].group(1).strip().upper()
        reason_match = _REASON_FIELD_RE.search(cleaned)
        reason = reason_match.group(1) if reason_match else ""
        return {"choice": choice, "reason": reason}

    # 4. Single-letter answer or explicit "Choice: X"
    stripped = cleaned.strip().strip(".").upper()
    if len(stripped) == 1 and stripped.isalpha():
        return {"choice": stripped, "reason": ""}

    ans_matches = list(_LEADING_ANSWER_RE.finditer(cleaned))
    if ans_matches:
        return {"choice": ans_matches[-1].group(1).strip().upper(), "reason": cleaned}

    return {"choice": None, "reason": ""}


class AudioJudge(Protocol):
    name: str
    model_id: str

    async def answer(
        self,
        question: str,
        choices: list[str],
        audio_paths: list[Path],
        audio_labels: list[str],
    ) -> str: ...

    async def aclose(self) -> None: ...


class SubprocessJudge:
    """Persistent GPU worker judge communicating via JSONL over stdin/stdout."""

    def __init__(
        self,
        *,
        name: str,
        model_id: str,
        python_bin: Path,
        worker_script: Path,
        worker_args: Sequence[str] = (),
        startup_timeout: float = 600.0,
        request_timeout: float = 300.0,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
        extra_env: dict[str, str] | None = None,
    ):
        self.name = name
        self.model_id = model_id
        self.python_bin = Path(python_bin)
        self.worker_script = Path(worker_script)
        self.worker_args = list(worker_args)
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)
        self.extra_env = dict(extra_env or {})

        self._proc: subprocess.Popen[str] | None = None
        self._lock = asyncio.Lock()
        self._stderr_thread: threading.Thread | None = None
        self._recent_stderr: list[str] = []

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONUSERBASE", None)
        env.pop("PYTHONPATH", None)
        env.update(self.extra_env)
        return env

    def _pump_stderr(self, pipe: Any) -> None:
        try:
            for line in pipe:
                text = line.rstrip("\r\n")
                self._recent_stderr.append(text)
                if len(self._recent_stderr) > 80:
                    del self._recent_stderr[:-80]
                print(f"[{self.name}] {text}", file=sys.stderr, flush=True)
        except Exception:
            pass

    def _start_sync(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self.python_bin.is_file():
            raise FileNotFoundError(f"{self.name} python binary not found: {self.python_bin}")
        if not self.worker_script.is_file():
            raise FileNotFoundError(f"{self.name} worker script not found: {self.worker_script}")

        cmd = [str(self.python_bin), "-s", str(self.worker_script), *self.worker_args]
        self._recent_stderr.clear()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=self._build_env(),
            start_new_session=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr,
            args=(self._proc.stderr,),
            daemon=True,
            name=f"{self.name}-stderr",
        )
        self._stderr_thread.start()

        deadline = time.monotonic() + self.startup_timeout
        assert self._proc.stdout is not None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._terminate_sync()
                tail = "\n".join(self._recent_stderr[-20:])
                raise TimeoutError(f"{self.name} worker startup timed out after {self.startup_timeout}s.\n{tail}")
            line = self._proc.stdout.readline()
            if not line:
                rc = self._proc.poll()
                self._terminate_sync()
                tail = "\n".join(self._recent_stderr[-20:])
                raise RuntimeError(f"{self.name} worker exited during startup (rc={rc}).\n{tail}")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                print(f"[{self.name}:stdout] {line.rstrip()}", file=sys.stderr, flush=True)
                continue
            if msg.get("type") == "ready":
                return
            if msg.get("type") == "error":
                self._terminate_sync()
                raise RuntimeError(f"{self.name} worker startup failed: {msg.get('error')}")

    def _query_sync(self, payload: dict[str, Any]) -> str:
        self._start_sync()
        assert self._proc is not None
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None

        req_id = payload["id"]
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

        while True:
            line = self._proc.stdout.readline()
            if not line:
                rc = self._proc.poll()
                self._terminate_sync()
                tail = "\n".join(self._recent_stderr[-20:])
                raise RuntimeError(f"{self.name} worker died while answering (rc={rc}).\n{tail}")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                print(f"[{self.name}:stdout] {line.rstrip()}", file=sys.stderr, flush=True)
                continue
            if msg.get("id") != req_id:
                continue
            if not msg.get("ok"):
                raise RuntimeError(f"{self.name} inference error: {msg.get('error')}")
            text = msg.get("text")
            if not isinstance(text, str):
                raise ValueError(f"{self.name} returned non-text response")
            return text

    def _terminate_sync(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5.0)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    async def warmup(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._start_sync)

    async def answer(
        self,
        question: str,
        choices: list[str],
        audio_paths: list[Path],
        audio_labels: list[str],
    ) -> str:
        payload = {
            "id": uuid.uuid4().hex,
            "system_prompt": SYSTEM_PROMPT,
            "user_prefix": USER_PREFIX,
            "question": question,
            "choices": list(choices),
            "audio_paths": [str(Path(p).resolve()) for p in audio_paths],
            "audio_labels": list(audio_labels),
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
        }
        async with self._lock:
            return await asyncio.wait_for(
                asyncio.to_thread(self._query_sync, payload),
                timeout=self.request_timeout + self.startup_timeout if self._proc is None else self.request_timeout,
            )

    async def aclose(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._terminate_sync)
