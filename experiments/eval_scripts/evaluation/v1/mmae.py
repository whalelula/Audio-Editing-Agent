"""MMAE rubric evaluation with static submissions or live Agent-run discovery."""
from __future__ import annotations

import argparse
import asyncio
import base64
import csv
from dataclasses import dataclass
import hashlib
import json
import logging
import mimetypes
import os
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any, Callable, Iterable
import zipfile


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = PROJECT_ROOT.parent / "data" / "MMAE" / "metadata.csv"
DEFAULT_BASE_URL = "http://127.0.0.1:18001/v1"
DEFAULT_MODEL = "Qwen3Omni-Instruct"
COMPLEXITIES = ("single", "multi-part", "multi-instruction", "multi-audio", "multi-round", "multi-hop")
MODALITIES = ("music", "speech", "sound", "music-speech", "sound-music", "sound-speech", "sound-music-speech")
TERMINAL_AGENT_STATUSES = {"completed", "uncertain", "incomplete", "agent_error", "cancelled"}
SYSTEM_PROMPT = (
    "You are an audio analysis assistant.\n\n"
    "Answer strictly from the factual content of the provided audio clips. Carefully listen before answering.\n\n"
    "Audio reference notation:\n"
    "- <audio output> or <audio input1> refers to the full clip.\n"
    "- [start:end] denotes a time slice, in seconds; omitted bounds mean the start/end. "
    "Negative values count backward from the end (e.g. [-0.5s:] is the last half-second); "
    "after resolving negative bounds, values outside the clip are clamped to its start/end.\n"
    "- An upload labeled <audio output[9.1s:13.6s]> already contains only that slice of the original "
    "audio, with out-of-range bounds clamped. Listen to the entire uploaded slice; do not slice it again. "
    "A label marked 'full clip fallback' supplies the entire original clip because the requested slice "
    "could not be prepared; use the question's interval within that full clip when possible. "
    "An upload marked 'rubric slicing disabled' contains the full original recording; "
    "time-slice references in the question and choices address positions within that recording. "
    "Labels ignore case and spacing.\n\n"
    "Do not invent unsupported details. Acknowledge ambiguity when the audio is insufficient."
)
USER_PREFIX = (
    "Based on the objective content of the uploaded audio, answer the following multiple-choice question. "
    "First perceive and reason about the audio, then choose exactly one option. Return only JSON with keys "
    '"reason" and "choice". Put the reason first and the final choice last. The choice must be one uppercase letter.'
)
_TIME_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_TIME_UNIT = r"(?:s(?:ec(?:ond)?s?)?)?"
REF_PATTERN = re.compile(
    r"<\s*audio\s+(?P<source>output|input\s*\d+)\s*"
    rf"(?P<slice>\[\s*(?:(?P<start>{_TIME_NUMBER})\s*{_TIME_UNIT})?\s*:\s*"
    rf"(?:(?P<end>{_TIME_NUMBER})\s*{_TIME_UNIT})?\s*\])?\s*>",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AudioReference:
    source: str
    sliced: bool = False
    start: float | None = None
    end: float | None = None

    @property
    def label(self) -> str:
        if not self.sliced:
            return f"<audio {self.source}>"
        start = "" if self.start is None else f"{self.start}s"
        end = "" if self.end is None else f"{self.end}s"
        return f"<audio {self.source}[{start}:{end}]>"


@dataclass(frozen=True)
class Rubric:
    rubric_id: str
    category: str
    question: str
    right_choice: str
    wrong_choices: tuple[str, ...]
    fixed_last: str


@dataclass
class Options:
    metrics_output_dir: Path
    metadata: Path = DEFAULT_METADATA
    submission_dir: Path | None = None
    manifest: Path | None = None
    watch_runs_dir: Path | None = None
    sample_ids: tuple[str, ...] = ()
    selection_file: Path | None = None
    complexities: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    base_urls: tuple[str, ...] = (DEFAULT_BASE_URL,)
    model: str = DEFAULT_MODEL
    api_key_env: str | None = None
    api_key_file: Path | None = None
    concurrency: int = 8
    retries: int = 3
    max_attempts: int = 10
    timeout: float = 300.0
    poll_interval: float = 2.0
    watch_timeout: float | None = None
    limit: int | None = None
    crop_rubric_audio: bool = False
    resume: bool = True


def load_metadata(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    path = path.resolve()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"MMAE metadata has no header: {path}")
        required = {"id", "complexity", "modality", "audio_files", "rubrics"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"MMAE metadata is missing columns: {sorted(missing)}")
        rows = []
        seen: set[str] = set()
        for line_number, raw in enumerate(reader, start=2):
            sample_id = raw.get("id", "").strip()
            if not sample_id:
                raise ValueError(f"metadata row {line_number} has an empty id")
            if sample_id in seen:
                raise ValueError(f"duplicate metadata id: {sample_id}")
            seen.add(sample_id)
            try:
                audio_files = json.loads(raw["audio_files"])
                rubric_values = json.loads(raw["rubrics"])
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in metadata row {line_number}: {exc}") from exc
            if not isinstance(audio_files, list) or not all(isinstance(value, str) for value in audio_files):
                raise ValueError(f"metadata row {line_number} audio_files must be a JSON string list")
            if not isinstance(rubric_values, list):
                raise ValueError(f"metadata row {line_number} rubrics must be a JSON list")
            rows.append({"raw": raw, "audio_files": audio_files, "rubric_values": rubric_values})
    if not rows:
        raise ValueError(f"MMAE metadata has no samples: {path}")
    return list(reader.fieldnames), rows


def select_items(items: list[dict[str, Any]], options: Options) -> list[dict[str, Any]]:
    selected_ids = list(options.sample_ids)
    if options.selection_file is not None:
        try:
            selection = json.loads(options.selection_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read MMAE selection file {options.selection_file}: {exc}") from exc
        file_ids = selection.get("selected_ids") if isinstance(selection, dict) else None
        if not isinstance(file_ids, list) or not all(isinstance(value, str) and value for value in file_ids):
            raise ValueError("MMAE selection file must contain a selected_ids string list")
        selected_ids.extend(file_ids)
    wanted_ids = set(selected_ids)
    if len(wanted_ids) != len(selected_ids):
        raise ValueError("--id values must be distinct")
    all_ids = {item["raw"]["id"] for item in items}
    unknown = sorted(wanted_ids - all_ids)
    if unknown:
        raise ValueError(f"MMAE ids are absent from metadata: {unknown[:5]}")
    selected = [
        item for item in items
        if (not wanted_ids or item["raw"]["id"] in wanted_ids)
        and (not options.complexities or item["raw"]["complexity"] in options.complexities)
        and (not options.modalities or item["raw"]["modality"] in options.modalities)
    ]
    if not selected:
        raise ValueError("no MMAE samples match the selected filters")
    if options.limit is not None:
        if options.limit < 1:
            raise ValueError("limit must be positive")
        selected = selected[:options.limit]
    return selected


def _manifest_path(submission_dir: Path, explicit: Path | None) -> Path:
    root = submission_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"submission directory does not exist: {root}")
    if explicit is not None:
        candidate = explicit if explicit.is_absolute() else root / explicit
        if not candidate.is_file():
            raise ValueError(f"submission manifest does not exist: {candidate}")
        return candidate.resolve()
    for name in ("submission.jsonl", "manifest.jsonl"):
        candidate = root / name
        if candidate.is_file():
            return candidate.resolve()
    candidates = sorted(root.glob("*.jsonl"))
    if len(candidates) == 1:
        return candidates[0].resolve()
    raise ValueError(f"could not choose a submission manifest in {root}; use --manifest")


def load_submission(submission_dir: Path, manifest: Path | None = None) -> tuple[Path, dict[str, Path]]:
    root = submission_dir.resolve()
    path = _manifest_path(root, manifest)
    outputs: dict[str, Path] = {}
    seen: set[str] = set()
    project_root = PROJECT_ROOT.resolve()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            sample_id = record.get("id") if isinstance(record, dict) else None
            audio_path = record.get("audio_path") if isinstance(record, dict) else None
            if not isinstance(sample_id, str) or not sample_id or not isinstance(audio_path, str):
                raise ValueError(f"{path}:{line_number} must contain string id and audio_path fields")
            if sample_id in seen:
                raise ValueError(f"duplicate submission id: {sample_id}")
            seen.add(sample_id)
            if not audio_path:
                continue
            relative = Path(audio_path)
            if relative.is_absolute():
                raise ValueError(f"submission audio_path must be relative: {audio_path}")
            resolved = (project_root / relative).resolve()
            try:
                resolved.relative_to(project_root)
            except ValueError as exc:
                raise ValueError(f"submission audio_path escapes the project root: {audio_path}") from exc
            if not resolved.is_file():
                raise ValueError(f"submission audio is missing for {sample_id}: {resolved}")
            outputs[sample_id] = resolved
    return path, outputs


def parse_rubrics(values: list[dict[str, Any]]) -> list[Rubric]:
    rubrics = []
    for index, raw in enumerate(values, start=1):
        category = raw.get("category")
        if category not in {"Instruction Following", "Consistency"}:
            continue
        wrong = raw.get("wrong_choices")
        if not isinstance(wrong, list) or not wrong or not all(isinstance(value, str) for value in wrong):
            raise ValueError(f"rubric R{index} has invalid wrong_choices")
        rubrics.append(Rubric(
            rubric_id=f"R{index}", category=category, question=str(raw["question"]),
            right_choice=str(raw["right_choice"]), wrong_choices=tuple(wrong[:-1]), fixed_last=wrong[-1],
        ))
    return rubrics


def audio_references(rubric: Rubric) -> list[AudioReference]:
    """Read full-clip and time-slice references from both the question and choices."""
    text = " ".join((rubric.question, rubric.right_choice, *rubric.wrong_choices, rubric.fixed_last))
    references = []
    for match in REF_PATTERN.finditer(text):
        reference = AudioReference(
            source=re.sub(r"\s+", "", match.group("source")).lower(),
            sliced=match.group("slice") is not None,
            start=float(match.group("start")) if match.group("start") is not None else None,
            end=float(match.group("end")) if match.group("end") is not None else None,
        )
        if reference not in references:
            references.append(reference)
    return references


def referenced_sources(rubric: Rubric) -> list[str]:
    return sorted({reference.source for reference in audio_references(rubric)})


def prepare_rubric_audio(
    rubric: Rubric, audio_map: dict[str, Path], segments_dir: Path,
    segment_cache: dict[AudioReference, Path], *, crop_rubric_audio: bool = False,
) -> tuple[list[Path], list[str]]:
    """Upload full sources by default; optionally prepare clamped rubric time slices."""
    if not crop_rubric_audio:
        references = audio_references(rubric)
        sources = list(dict.fromkeys(ref.source for ref in references if ref.source in audio_map))
        labels = [f"<audio {source}>" for source in sources]
        return [audio_map[source] for source in sources], labels
    paths, labels = [], []
    samples = {}
    for reference in audio_references(rubric):
        if reference.source not in audio_map:
            continue
        path = audio_map[reference.source]
        if reference.sliced:
            if reference not in segment_cache:
                import soundfile as sf
                from speech_agent.audio.dsp import process_sample
                from speech_agent.audio.types import AudioSample

                try:
                    if reference.source not in samples:
                        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
                        samples[reference.source] = AudioSample(data, sample_rate, file_path=str(path))
                    sample = samples[reference.source]
                    start = 0.0 if reference.start is None else reference.start
                    end = sample.duration if reference.end is None else reference.end
                    if start < 0:
                        start += sample.duration
                    if end < 0:
                        end += sample.duration
                    start = min(sample.duration, max(0.0, start))
                    end = min(sample.duration, max(0.0, end))
                    audio = process_sample(sample, source_offset=start, source_end=end)
                except ValueError as exc:
                    # Invalid source formats and spans must not prevent judging the full source.
                    LOGGER.warning("Cannot prepare slice %s; using full clip: %s", reference.label, exc)
                    segment_cache[reference] = path
                else:
                    segments_dir.mkdir(parents=True, exist_ok=True)
                    segment_path = segments_dir / f"{reference.source}_{len(segment_cache):04d}.wav"
                    sf.write(segment_path, audio, sample.sample_rate, subtype="FLOAT")
                    segment_cache[reference] = segment_path
            full_clip_fallback = segment_cache[reference] == path
            path = segment_cache[reference]
        else:
            full_clip_fallback = False
        paths.append(path)
        labels.append(reference.label + (" (full clip fallback; no slicing applied)" if full_clip_fallback else ""))
    return paths, labels


def shuffled_choices(rubric: Rubric, sample_id: str, attempt: int) -> tuple[list[str], str]:
    choices = [rubric.right_choice, *rubric.wrong_choices]
    random.Random(f"{sample_id}:{rubric.rubric_id}:{attempt}").shuffle(choices)
    choices.append(rubric.fixed_last)
    return choices, chr(ord("A") + choices.index(rubric.right_choice))


def parse_response(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            value = json.loads(match.group(0))
        else:
            letter = text.strip().upper()
            return {"choice": letter if len(letter) == 1 and letter.isalpha() else None, "reason": ""}
    return value if isinstance(value, dict) else {"choice": None, "reason": ""}


def load_api_key(env_name: str | None, key_file: Path | None) -> str | None:
    if env_name:
        value = os.environ.get(env_name, "").strip()
        if value:
            return value
    if key_file is not None:
        try:
            value = key_file.expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"cannot read evaluation API key file: {key_file}") from exc
        if value:
            return value
    if env_name or key_file is not None:
        raise ValueError("configured evaluation API key is empty")
    return None


class QwenOmniJudge:
    def __init__(
        self, base_urls: Iterable[str], model: str, timeout: float,
        api_key: str | None = None,
    ):
        self.base_urls = [value.rstrip("/") for value in base_urls if value.strip()]
        if not self.base_urls:
            raise ValueError("at least one Qwen3-Omni base URL is required")
        self.model = model
        self.timeout = timeout
        self.api_key = api_key
        self._index = 0
        self._lock = asyncio.Lock()
        self._client: Any | None = None

    async def _next_url(self) -> str:
        async with self._lock:
            value = self.base_urls[self._index % len(self.base_urls)]
            self._index += 1
            return value

    async def answer(self, question: str, choices: list[str], audio_paths: list[Path], audio_labels: list[str]) -> str:
        import httpx
        content: list[dict[str, Any]] = []
        for path, label in zip(audio_paths, audio_labels):
            mime_type = mimetypes.guess_type(path)[0] or "audio/wav"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.extend((
                {"type": "text", "text": f"{label}: "},
                {"type": "audio_url", "audio_url": {"url": f"data:{mime_type};base64,{encoded}"}},
            ))
        choices_text = "\n".join(f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices))
        content.append({"type": "text", "text": f"{USER_PREFIX}\n\nQuestion:\n{question}\n\nChoices:\n{choices_text}"})
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
            "temperature": 0.7, "max_tokens": 4096, "stream": False,
        }
        client = self._client
        if client is None:
            async with self._lock:
                if self._client is None:
                    timeout = httpx.Timeout(connect=10.0, read=self.timeout, write=60.0, pool=10.0)
                    headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
                    limits = httpx.Limits(max_connections=100, max_keepalive_connections=32)
                    self._client = httpx.AsyncClient(
                        timeout=timeout, trust_env=False, headers=headers, limits=limits,
                    )
                client = self._client
        response = await client.post(f"{await self._next_url()}/chat/completions", json=payload)
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        if not isinstance(text, str):
            raise ValueError("Qwen3-Omni response content is not text")
        return text

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


_TRANSIENT_ERROR_MARKERS = (
    "429", "500", "502", "503", "504", "rate limit", "too many requests",
    "timeout", "timed out", "server error", "connection", "remotely closed",
)


async def score_rubric(
    client: Any, sample_id: str, rubric: Rubric, audio_paths: list[Path], audio_labels: list[str],
    retries: int, max_attempts: int, timeout: float, progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    votes: list[int] = []
    details: list[dict[str, Any]] = []
    errors: list[str] = []
    attempt = 0
    while len(votes) < retries and attempt < max_attempts:
        attempt += 1
        choices, right_letter = shuffled_choices(rubric, sample_id, attempt)
        valid_letters = {chr(65 + index) for index in range(len(choices))}
        backoff = 0.0
        try:
            raw = await asyncio.wait_for(client.answer(rubric.question, choices, audio_paths, audio_labels), timeout)
            parsed = parse_response(raw)
            choice = str(parsed.get("choice") or "").strip().upper()
            score = 1 if choice == right_letter else 0
            detail = {
                "choices": [f"{chr(65 + index)}. {value}" for index, value in enumerate(choices)],
                "right_letter": right_letter, "model_choice": choice, "score": None,
                "reason": str(parsed.get("reason") or ""), "raw_response": raw,
            }
            if len(choice) == 1 and choice in valid_letters:
                votes.append(score)
                detail["score"] = score
            else:
                errors.append(f"invalid_choice:{choice!r}")
            details.append(detail)
        except Exception as exc:
            err_text = str(exc).strip() or type(exc).__name__
            errors.append(err_text)
            if len(votes) < retries and attempt < max_attempts:
                lowered = err_text.lower()
                if any(marker in lowered for marker in _TRANSIENT_ERROR_MARKERS):
                    backoff = min(8.0, 0.5 * (2 ** min(attempt - 1, 4)))
        if progress:
            progress("attempt")
        if backoff > 0:
            await asyncio.sleep(backoff)
    return {
        "rubric_id": rubric.rubric_id, "category": rubric.category, "question": rubric.question,
        "right_choice": rubric.right_choice, "scores": votes,
        "score": 1 if sum(votes) > retries / 2 else 0,
        "attempts": attempt, "attempts_detail": details, "errors": errors,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _output_fingerprint(output: Path | None, task_dir: Path | None = None) -> dict[str, Any]:
    report_sha256 = None
    if task_dir is not None:
        report_path = task_dir / "report.json"
        if report_path.is_file():
            report_sha256 = _file_sha256(report_path)
    if output is None:
        return {
            "edited_audio_path": None,
            "output_sha256": None,
            "output_size": None,
            "output_mtime_ns": None,
            "report_sha256": report_sha256,
        }
    resolved = output.resolve()
    stat = resolved.stat()
    return {
        "edited_audio_path": str(resolved),
        "output_sha256": _file_sha256(resolved),
        "output_size": stat.st_size,
        "output_mtime_ns": stat.st_mtime_ns,
        "report_sha256": report_sha256,
    }


def _load_resume_cache(
    options: Options,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], float | None]:
    if not options.resume:
        return {}, {}, None
    output_dir = options.metrics_output_dir.resolve()
    results_path = output_dir / "results.jsonl"
    if not results_path.is_file():
        return {}, {}, None
    metrics_path = output_dir / "metrics.json"
    if metrics_path.is_file():
        try:
            cached_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_metrics = {}
        if (
            isinstance(cached_metrics, dict)
            and "crop_rubric_audio" in cached_metrics
            and bool(cached_metrics["crop_rubric_audio"]) != bool(options.crop_rubric_audio)
        ):
            print(
                "\nMMAE resume skipped: crop_rubric_audio changed "
                f"({cached_metrics['crop_rubric_audio']} -> {options.crop_rubric_audio})",
                file=os.sys.stderr,
            )
            return {}, {}, None
    try:
        results_mtime = results_path.stat().st_mtime
        lines = results_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}, {}, None
    rows_by_sample: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("sample_id"), str):
            rows_by_sample.setdefault(row["sample_id"], []).append(row)
    meta_by_sample: dict[str, dict[str, Any]] = {}
    per_sample_path = output_dir / "per_sample.json"
    if per_sample_path.is_file():
        try:
            per_sample = json.loads(per_sample_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            per_sample = []
        if isinstance(per_sample, list):
            for entry in per_sample:
                if isinstance(entry, dict) and isinstance(entry.get("sample_id"), str):
                    meta_by_sample[entry["sample_id"]] = entry
    return rows_by_sample, meta_by_sample, results_mtime


def _try_reuse_cached_sample(
    sample_id: str,
    sample_index: int,
    item: dict[str, Any],
    output: Path | None,
    completion_status: str,
    cached_rows: list[dict[str, Any]] | None,
    cached_meta: dict[str, Any] | None,
    results_mtime: float | None,
    options: Options,
    task_dir: Path | None = None,
) -> list[dict[str, Any]] | None:
    if not cached_rows:
        return None
    expected_rubrics = parse_rubrics(item["rubric_values"])
    if len(cached_rows) != len(expected_rubrics):
        return None
    by_rid: dict[str, dict[str, Any]] = {}
    for row in cached_rows:
        rid = row.get("rubric_id")
        if not isinstance(rid, str) or rid in by_rid:
            return None
        by_rid[rid] = row
    has_prediction = output is not None
    ordered_rows: list[dict[str, Any]] = []
    for rubric in expected_rubrics:
        row = by_rid.get(rubric.rubric_id)
        if row is None:
            return None
        if (
            row.get("category") != rubric.category
            or row.get("question") != rubric.question
            or row.get("right_choice") != rubric.right_choice
            or row.get("completion_status") != completion_status
            or bool(row.get("has_prediction")) != has_prediction
        ):
            return None
        if has_prediction:
            errors = row.get("errors") or []
            audio_prep_err = any(str(e).startswith("audio_preparation_error:") for e in errors)
            scores = row.get("scores") or []
            attempts = int(row.get("attempts") or 0)
            if not audio_prep_err and len(scores) < options.retries and attempts < options.max_attempts:
                return None
        ordered_rows.append(row)

    try:
        fingerprint = _output_fingerprint(output, task_dir)
    except OSError:
        return None

    first = ordered_rows[0]
    if output is not None:
        cached_sha = first.get("output_sha256") or (cached_meta or {}).get("output_sha256")
        if cached_sha:
            if cached_sha != fingerprint["output_sha256"]:
                return None
        else:
            cached_path = first.get("edited_audio_path") or (cached_meta or {}).get("edited_audio_path")
            if cached_path is not None:
                try:
                    if str(Path(cached_path).resolve()) != fingerprint["edited_audio_path"]:
                        return None
                except OSError:
                    return None
            if results_mtime is None:
                return None
            try:
                if output.stat().st_mtime > results_mtime:
                    return None
                if task_dir is not None:
                    report_path = task_dir / "report.json"
                    if report_path.is_file() and report_path.stat().st_mtime > results_mtime:
                        return None
            except OSError:
                return None
    else:
        if task_dir is not None:
            report_path = task_dir / "report.json"
            cached_report_sha = first.get("report_sha256") or (cached_meta or {}).get("report_sha256")
            if cached_report_sha:
                if cached_report_sha != fingerprint["report_sha256"]:
                    return None
            elif results_mtime is None:
                return None
            elif report_path.is_file():
                try:
                    if report_path.stat().st_mtime > results_mtime:
                        return None
                except OSError:
                    return None

    reused: list[dict[str, Any]] = []
    for row in ordered_rows:
        copied = dict(row)
        copied["sample_index"] = sample_index
        copied.update(fingerprint)
        reused.append(copied)
    return reused


def _input_audio_map(item: dict[str, Any], metadata_root: Path) -> dict[str, Path]:
    audio_map = {}
    for index, value in enumerate(item["audio_files"], start=1):
        path = Path(value)
        resolved = path.resolve() if path.is_absolute() else (metadata_root / path).resolve()
        if not resolved.is_file():
            raise ValueError(f"input audio is missing for {item['raw']['id']}: {resolved}")
        audio_map[f"input{index}"] = resolved
    return audio_map


async def _score_sample(
    client: Any, sample_index: int, item: dict[str, Any], output: Path | None,
    metadata_root: Path, retries: int, max_attempts: int, timeout: float,
    completion_status: str, audio_segments_dir: Path, progress: Callable[[str], None] | None = None,
    *, crop_rubric_audio: bool = False, task_dir: Path | None = None,
) -> list[dict[str, Any]]:
    sample_id = item["raw"]["id"]
    rubrics = parse_rubrics(item["rubric_values"])
    audio_map = _input_audio_map(item, metadata_root)
    if output is not None:
        audio_map["output"] = output
    fingerprint = await asyncio.to_thread(_output_fingerprint, output, task_dir)
    rows = []
    segment_cache: dict[AudioReference, Path] = {}
    for rubric in rubrics:
        base = {
            "sample_index": sample_index, "sample_id": sample_id,
            "complexity": item["raw"]["complexity"], "modality": item["raw"]["modality"],
            "operations": json.loads(item["raw"].get("operations") or "[]"),
            "has_prediction": output is not None, "completion_status": completion_status,
            **fingerprint,
        }
        if output is None:
            base.update({
                "rubric_id": rubric.rubric_id, "category": rubric.category, "question": rubric.question,
                "right_choice": rubric.right_choice, "scores": [], "score": 0, "attempts": 0,
                "attempts_detail": [], "errors": ["missing_prediction"],
            })
        else:
            sources = referenced_sources(rubric)
            missing_sources = [source for source in sources if source not in audio_map]
            base["missing_audio_sources"] = missing_sources
            try:
                paths, labels = await asyncio.to_thread(
                    prepare_rubric_audio, rubric, audio_map, audio_segments_dir, segment_cache,
                    crop_rubric_audio=crop_rubric_audio,
                )
            except Exception as exc:
                base.update({
                    "rubric_id": rubric.rubric_id, "category": rubric.category, "question": rubric.question,
                    "right_choice": rubric.right_choice, "scores": [], "score": 0, "attempts": 0,
                    "attempts_detail": [], "errors": [f"audio_preparation_error: {exc}"], "audio_map": {},
                })
            else:
                base["audio_map"] = {label: str(path) for label, path in zip(labels, paths)}
                base.update(await score_rubric(
                    client, sample_id, rubric, paths, labels, retries, max_attempts, timeout, progress,
                ))
        rows.append(base)
        if progress:
            progress("rubric")
    return rows


def build_per_sample(
    rows: list[dict[str, Any]], selected: list[dict[str, Any]], outputs: dict[str, Path],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["sample_id"], []).append(row)
    result = []
    for item in selected:
        sample_id = item["raw"]["id"]
        if sample_id not in grouped:
            continue
        sample_rows = grouped[sample_id]
        if_values = [row["score"] for row in sample_rows if row["category"] == "Instruction Following"]
        cr_values = [row["score"] for row in sample_rows if row["category"] == "Consistency"]
        result.append({
            "sample_id": sample_id, "complexity": item["raw"]["complexity"], "modality": item["raw"]["modality"],
            "completion_status": sample_rows[0]["completion_status"],
            "has_prediction": sample_id in outputs,
            "edited_audio_path": str(outputs[sample_id]) if sample_id in outputs else None,
            "output_sha256": sample_rows[0].get("output_sha256"),
            "report_sha256": sample_rows[0].get("report_sha256"),
            "IFR": sum(if_values) / len(if_values) if if_values else None,
            "CR": sum(cr_values) / len(cr_values) if cr_values else None,
            "EMR": 1 if sample_rows and all(row["score"] == 1 for row in sample_rows) else 0,
        })
    return result


def build_metrics(
    per_sample: list[dict[str, Any]], rows: list[dict[str, Any]], options: Options, expected_samples: int,
) -> dict[str, Any]:
    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None
    return {
        "samples": len(per_sample), "expected_samples": expected_samples,
        "crop_rubric_audio": options.crop_rubric_audio,
        "finished": len(per_sample) == expected_samples,
        "predicted_samples": sum(value["has_prediction"] for value in per_sample),
        "zero_scored_samples": sum(not value["has_prediction"] for value in per_sample),
        "rubrics": len(rows), "complexity": list(options.complexities) or ["all"],
        "modality": list(options.modalities) or ["all"],
        "rubrics_with_missing_audio_sources": sum(bool(value.get("missing_audio_sources")) for value in rows),
        "IFR": mean([float(value["IFR"]) for value in per_sample if value["IFR"] is not None]),
        "CR": mean([float(value["CR"]) for value in per_sample if value["CR"] is not None]),
        "EMR": mean([float(value["EMR"]) for value in per_sample]),
    }


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _write_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    _atomic_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _xml_text(value: Any) -> str:
    from xml.sax.saxutils import escape
    text = "" if value is None else str(value)
    return escape("".join(char for char in text if char in "\t\n\r" or ord(char) >= 32)[:32767])


def _column_name(index: int) -> str:
    value = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        value = chr(65 + remainder) + value
    return value


def write_xlsx(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    """Write a dependency-free single-sheet XLSX report."""
    all_rows = [headers, *rows]
    sheet_rows = []
    for row_index, values in enumerate(all_rows, start=1):
        cells = []
        for column_index, value in enumerate(values, start=1):
            ref = f"{_column_name(column_index)}{row_index}"
            style = 1 if row_index == 1 else 2
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cells.append(f'<c r="{ref}" s="{style}"><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr" s="{style}"><is><t xml:space="preserve">{_xml_text(value)}</t></is></c>')
        sheet_rows.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    last = f"{_column_name(len(headers))}{len(all_rows)}"
    worksheet = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="A1:{last}"/><sheetData>{"".join(sheet_rows)}</sheetData><autoFilter ref="A1:{last}"/></worksheet>'
    )
    content_types = '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>'
    root_rels = '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>'
    workbook = '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Evaluation" sheetId="1" r:id="rId1"/></sheets></workbook>'
    workbook_rels = '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'
    styles = '<?xml version="1.0" encoding="UTF-8"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="2"><font><sz val="10"/></font><font><b/><color rgb="FFFFFFFF"/><sz val="10"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/></patternFill></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="3"><xf/><xf fontId="1" fillId="2"/><xf applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf></cellXfs></styleSheet>'
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", content_types)
            archive.writestr("_rels/.rels", root_rels)
            archive.writestr("xl/workbook.xml", workbook)
            archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
            archive.writestr("xl/styles.xml", styles)
            archive.writestr("xl/worksheets/sheet1.xml", worksheet)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _write_reports(
    options: Options, headers: list[str], selected: list[dict[str, Any]],
    rows: list[dict[str, Any]], outputs: dict[str, Path], source: str,
) -> dict[str, Any]:
    rows.sort(key=lambda row: (row["sample_index"], int(row["rubric_id"][1:])))
    per_sample = build_per_sample(rows, selected, outputs)
    metrics = build_metrics(per_sample, rows, options, len(selected))
    output_dir = options.metrics_output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "results.jsonl", rows)
    _write_json(output_dir / "per_sample.json", per_sample)
    _write_json(output_dir / "metrics.json", {**metrics, "source": source})
    by_sample: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_sample.setdefault(row["sample_id"], []).append(row)
    sample_lookup = {value["sample_id"]: value for value in per_sample}
    excel_rows = []
    for item in selected:
        sample_id = item["raw"]["id"]
        if sample_id not in sample_lookup:
            continue
        sample = sample_lookup[sample_id]
        compact = {
            "IFR": sample["IFR"], "CR": sample["CR"], "EMR": sample["EMR"],
            "completion_status": sample["completion_status"],
            "rubrics": [{"rubric_id": row["rubric_id"], "score": row["score"],
                         "votes": row["scores"], "errors": row["errors"]}
                        for row in by_sample[sample_id]],
        }
        metadata_values = [
            int(item["raw"][header]) if header in {"num_messages", "num_audios", "num_rubrics"}
            and item["raw"].get(header) else item["raw"].get(header, "")
            for header in headers
        ]
        excel_rows.append([
            *metadata_values, str(outputs[sample_id]) if sample_id in outputs else "",
            json.dumps(compact, ensure_ascii=False, separators=(",", ":")),
        ])
    write_xlsx(output_dir / "evaluation.xlsx", [*headers, "edited_audio_path", "qwen_judgment"], excel_rows)
    return {**metrics, "output_dir": str(output_dir)}


def _read_agent_report(task_dir: Path) -> tuple[str, Path | None] | None:
    report_path = task_dir / "report.json"
    if not report_path.is_file():
        return None
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    status = report.get("status")
    if status not in TERMINAL_AGENT_STATUSES:
        return None
    if status != "completed" or not report.get("output_path"):
        return str(status), None
    output = task_dir / "output.wav"
    if not output.is_file():
        return None
    return str(status), output.resolve()


async def evaluate(options: Options, client: Any | None = None) -> dict[str, Any]:
    if options.concurrency < 1 or options.retries < 1 or options.max_attempts < options.retries:
        raise ValueError("concurrency/retries must be positive and max_attempts must be >= retries")
    if options.poll_interval <= 0 or options.watch_timeout is not None and options.watch_timeout <= 0:
        raise ValueError("poll interval and watch timeout must be positive")
    if (options.submission_dir is None) == (options.watch_runs_dir is None):
        raise ValueError("choose exactly one of --submission-dir or --watch-runs-dir")
    headers, all_items = load_metadata(options.metadata)
    selected = select_items(all_items, options)
    all_ids = {item["raw"]["id"] for item in all_items}
    outputs: dict[str, Path] = {}
    completion_statuses: dict[str, str] = {}
    if options.submission_dir is not None:
        manifest, outputs = load_submission(options.submission_dir, options.manifest)
        unknown = sorted(set(outputs) - all_ids)
        if unknown:
            raise ValueError(f"submission contains ids absent from metadata: {unknown[:5]}")
        source = str(manifest)
        completion_statuses = {item["raw"]["id"]: "submission" for item in selected}
    else:
        source = str(options.watch_runs_dir.resolve())
    judge = client or QwenOmniJudge(
        options.base_urls, options.model, options.timeout,
        api_key=load_api_key(options.api_key_env, options.api_key_file),
    )
    semaphore = asyncio.Semaphore(options.concurrency)
    total_rubrics = sum(len(parse_rubrics(item["rubric_values"])) for item in selected)
    completed_samples = completed_rubrics = judge_attempts = reused_samples = 0

    def progress(event: str) -> None:
        nonlocal completed_samples, completed_rubrics, judge_attempts
        if event == "sample":
            completed_samples += 1
        elif event == "rubric":
            completed_rubrics += 1
        elif event == "attempt":
            judge_attempts += 1
        waiting = len(selected) - completed_samples
        reused_part = f" | {reused_samples} reused" if reused_samples else ""
        print(
            f"\rMMAE evaluation: {completed_samples}/{len(selected)} samples | "
            f"{completed_rubrics}/{total_rubrics} rubrics | {judge_attempts} judge attempts | "
            f"{waiting} pending{reused_part}",
            end="\n" if event == "finish" else "", file=os.sys.stderr, flush=True,
        )

    async def bounded(
        index: int, item: dict[str, Any], output: Path | None, status: str, task_dir: Path | None,
    ):
        async with semaphore:
            return await _score_sample(
                judge, index, item, output, options.metadata.resolve().parent,
                options.retries, options.max_attempts, options.timeout, status,
                options.metrics_output_dir.resolve() / "audio_segments" / f"{index:06d}", progress,
                crop_rubric_audio=options.crop_rubric_audio, task_dir=task_dir,
            )

    cached_rows_by_sample, cached_meta_by_sample, results_mtime = _load_resume_cache(options)
    indexed = {item["raw"]["id"]: (index, item) for index, item in enumerate(selected)}
    pending = set(indexed)
    active: dict[asyncio.Task, str] = {}
    rubric_rows: list[dict[str, Any]] = []
    last_discovery = time.monotonic()
    progress("start")
    try:
        while pending or active:
            if options.submission_dir is not None:
                ready = sorted(pending)
            else:
                ready = []
                for sample_id in sorted(pending):
                    _, item = indexed[sample_id]
                    task_dir = options.watch_runs_dir / item["raw"]["modality"] / sample_id
                    discovered = _read_agent_report(task_dir)
                    if discovered is None:
                        continue
                    status, output = discovered
                    completion_statuses[sample_id] = status
                    if output is not None:
                        outputs[sample_id] = output
                    ready.append(sample_id)
                if ready:
                    last_discovery = time.monotonic()
            reused_in_batch = 0
            for sample_id in ready:
                index, item = indexed[sample_id]
                task_dir = (
                    options.watch_runs_dir / item["raw"]["modality"] / sample_id
                    if options.watch_runs_dir is not None else None
                )
                reused = _try_reuse_cached_sample(
                    sample_id, index, item, outputs.get(sample_id), completion_statuses[sample_id],
                    cached_rows_by_sample.get(sample_id), cached_meta_by_sample.get(sample_id),
                    results_mtime, options, task_dir=task_dir,
                )
                if reused is not None:
                    rubric_rows.extend(reused)
                    completed_samples += 1
                    completed_rubrics += len(reused)
                    reused_samples += 1
                    reused_in_batch += 1
                    pending.remove(sample_id)
                    continue
                if options.watch_runs_dir is not None:
                    print(
                        f"\nMMAE discovered {sample_id}: status={completion_statuses[sample_id]}, "
                        f"output={outputs.get(sample_id)}",
                        file=os.sys.stderr,
                    )
                task = asyncio.create_task(bounded(
                    index, item, outputs.get(sample_id), completion_statuses[sample_id], task_dir,
                ))
                active[task] = sample_id
                pending.remove(sample_id)
            if reused_in_batch:
                print(
                    f"\nMMAE resumed {reused_in_batch} cached sample(s) "
                    f"(total reused={reused_samples}, active={len(active)}, pending={len(pending)})",
                    file=os.sys.stderr,
                )
                progress("resume")
                _write_reports(options, headers, selected, rubric_rows, outputs, source)
            if not active:
                if not pending:
                    break
                if pending and options.watch_runs_dir is not None:
                    # Drain any already-discovered outputs first, then stop when
                    # the producer explicitly pauses instead of waiting for hours.
                    for name in ('.batch-pause-requested.json', 'batch-results.json'):
                        try:
                            batch = json.loads((options.watch_runs_dir/name).read_text(encoding='utf-8'))
                        except (OSError, ValueError):
                            continue
                        if isinstance(batch, dict) and (batch.get('paused') or name.startswith('.')):
                            reason = batch.get('pause_reason') or batch.get('reason') or 'batch paused'
                            raise RuntimeError(f'Agent batch paused with {len(pending)} unevaluated samples: {reason}')
                if options.watch_timeout is not None and time.monotonic() - last_discovery >= options.watch_timeout:
                    raise TimeoutError(f"no completed Agent task discovered for {options.watch_timeout:g} seconds")
                await asyncio.sleep(options.poll_interval)
                continue
            done, _ = await asyncio.wait(
                active, timeout=options.poll_interval, return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                active.pop(task)
                rubric_rows.extend(await task)
                progress("sample")
                _write_reports(options, headers, selected, rubric_rows, outputs, source)
    except BaseException:
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)
        raise
    finally:
        progress("finish")
        close = getattr(judge, "aclose", None)
        if close:
            await close()
    return _write_reports(options, headers, selected, rubric_rows, outputs, source)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--submission-dir", type=Path, help="Static submission directory containing JSONL manifest.")
    source.add_argument("--watch-runs-dir", type=Path, help="Watch Agent runs at <root>/<modality>/<id>/report.json.")
    parser.add_argument("--metrics-output-dir", "--output-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--manifest", type=Path, help="Manifest path for static mode.")
    parser.add_argument("--id", dest="sample_ids", action="append", default=[], help="Evaluate one ID; repeat for several.")
    parser.add_argument("--selection-file", type=Path, help="Read selected_ids from mmae-batch batch-selection.json.")
    parser.add_argument("--complexity", action="append", choices=COMPLEXITIES, default=[])
    parser.add_argument("--modality", action="append", choices=MODALITIES, default=[])
    parser.add_argument("--base-urls", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-env")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--watch-timeout", type=float, help="Fail after this many seconds without a newly completed task.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--crop-rubric-audio", action=argparse.BooleanOptionalAction, default=False,
                        help="Crop audio to rubric time spans; default uploads full recordings.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="Skip already-evaluated samples whose output audio is unchanged; default enabled.")


def options_from_args(args: argparse.Namespace) -> Options:
    return Options(
        submission_dir=args.submission_dir, watch_runs_dir=args.watch_runs_dir,
        metrics_output_dir=args.metrics_output_dir, metadata=args.metadata, manifest=args.manifest,
        sample_ids=tuple(args.sample_ids), selection_file=args.selection_file,
        complexities=tuple(args.complexity),
        modalities=tuple(args.modality),
        base_urls=tuple(value.strip() for value in args.base_urls.split(",") if value.strip()),
        model=args.model, api_key_env=args.api_key_env, api_key_file=args.api_key_file,
        concurrency=args.concurrency, retries=args.retries,
        max_attempts=args.max_attempts, timeout=args.timeout, poll_interval=args.poll_interval,
        watch_timeout=args.watch_timeout, limit=args.limit,
        crop_rubric_audio=args.crop_rubric_audio,
        resume=args.resume,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate MMAE outputs with Qwen3-Omni Judge.")
    add_arguments(parser)
    try:
        result = asyncio.run(evaluate(options_from_args(parser.parse_args(argv))))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
