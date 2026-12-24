"""Version 2 MMAE rubric evaluation: 3-model panel voting (Qwen3-Omni + MOSS-Audio + Audio-Flamingo).

Each rubric receives 3 votes — one from each judge:
  1. qwen3-omni     (SiliconFlow / OpenAI-compatible API)
  2. moss-audio     (local GPU resident worker: MOSS-Audio-8B-Instruct)
  3. audio-flamingo (local GPU resident worker: nvidia/audio-flamingo-next-hf)

Majority vote (sum(votes) >= 2) determines the rubric score.
Local GPU judges run sequentially (one resident at a time) so a single 24GB RTX 4090
can evaluate arbitrarily many samples cleanly without OOM. Per-judge checkpoints under
<metrics_output_dir>/votes_by_judge/ enable lossless resume after preemption/requeue.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Sequence

from evaluation.v1.mmae import (
    COMPLEXITIES,
    DEFAULT_METADATA,
    MODALITIES,
    Rubric,
    _TRANSIENT_ERROR_MARKERS,
    _input_audio_map,
    _output_fingerprint,
    _read_agent_report,
    _write_json,
    _write_jsonl,
    load_api_key,
    load_metadata,
    load_submission,
    parse_rubrics,
    prepare_rubric_audio,
    referenced_sources,
    select_items,
    write_xlsx,
)
from evaluation.judges.base import parse_judge_response
from evaluation.judges.qwen_omni import QwenOmniJudge
from evaluation.judges.moss_audio import (
    DEFAULT_MOSS_CHECKPOINT,
    DEFAULT_MOSS_PYTHON,
    DEFAULT_MOSS_REPO,
    MossAudioJudge,
)
from evaluation.judges.audio_flamingo import (
    DEFAULT_AF_CHECKPOINT,
    DEFAULT_AF_PYTHON,
    AudioFlamingoJudge,
)

LOGGER = logging.getLogger(__name__)
EVALUATION_VERSION = "v2_3model_votes"
DEFAULT_JUDGE_ORDER = ("qwen3-omni", "moss-audio", "audio-flamingo")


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

    # Judge 1: Qwen3-Omni (API)
    qwen_base_urls: tuple[str, ...] = ("https://api.siliconflow.cn/v1",)
    qwen_model: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    qwen_api_key_env: str | None = "QWEN_CAPTIONER_API_KEY"
    qwen_api_key_file: Path | None = Path("/mnt/data4/zhangjunan/workspace/wanglu/.secrets/qwen_captioner_api_key")
    qwen_concurrency: int = 6

    # Judge 2: MOSS-Audio (local GPU)
    moss_python: Path = DEFAULT_MOSS_PYTHON
    moss_checkpoint: Path = DEFAULT_MOSS_CHECKPOINT
    moss_repo: Path = DEFAULT_MOSS_REPO
    moss_device: str = "cuda:0"
    moss_enable_time_marker: bool = True

    # Judge 3: Audio-Flamingo (local GPU)
    af_python: Path = DEFAULT_AF_PYTHON
    af_checkpoint: Path = DEFAULT_AF_CHECKPOINT
    af_device: str = "cuda:0"

    # Shared inference / evaluation controls
    max_attempts_per_judge: int = 5
    timeout: float = 300.0
    startup_timeout: float = 600.0
    temperature: float = 0.7
    max_new_tokens: int = 1024
    poll_interval: float = 10.0
    watch_timeout: float | None = None
    limit: int | None = None
    crop_rubric_audio: bool = False
    resume: bool = True
    overlap_qwen_with_gpu: bool = True


def shuffled_choices_for_judge(
    rubric: Rubric,
    sample_id: str,
    judge_name: str,
    attempt: int,
) -> tuple[list[str], str]:
    choices = [rubric.right_choice, *rubric.wrong_choices]
    random.Random(f"{sample_id}:{rubric.rubric_id}:{judge_name}:{attempt}").shuffle(choices)
    choices.append(rubric.fixed_last)
    return choices, chr(ord("A") + choices.index(rubric.right_choice))


def _vote_key(sample_id: str, rubric_id: str, output_sha256: str | None) -> tuple[str, str, str]:
    return (sample_id, rubric_id, output_sha256 or "")


def _checkpoint_path(output_dir: Path, judge_name: str) -> Path:
    return output_dir / "votes_by_judge" / f"{judge_name}.jsonl"


def _load_judge_checkpoint(
    path: Path,
    *,
    crop_rubric_audio: bool,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    cached: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.is_file():
        return cached
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return cached
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        if bool(rec.get("crop_rubric_audio", False)) != bool(crop_rubric_audio):
            continue
        sid = rec.get("sample_id")
        rid = rec.get("rubric_id")
        if not isinstance(sid, str) or not isinstance(rid, str):
            continue
        if rec.get("vote") is None and not rec.get("exhausted"):
            continue
        key = _vote_key(sid, rid, rec.get("output_sha256"))
        cached[key] = rec
    return cached


def _append_checkpoint_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


async def _single_judge_vote(
    judge: Any,
    judge_name: str,
    sample_id: str,
    rubric: Rubric,
    audio_paths: list[Path],
    audio_labels: list[str],
    *,
    max_attempts: int,
    timeout: float,
    output_sha256: str | None,
    crop_rubric_audio: bool,
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    errors: list[str] = []
    vote: int | None = None
    attempt = 0

    while vote is None and attempt < max_attempts:
        attempt += 1
        choices, right_letter = shuffled_choices_for_judge(rubric, sample_id, judge_name, attempt)
        valid_letters = {chr(65 + index) for index in range(len(choices))}
        backoff = 0.0
        try:
            raw = await asyncio.wait_for(
                judge.answer(rubric.question, choices, audio_paths, audio_labels),
                timeout,
            )
            parsed = parse_judge_response(raw)
            choice = str(parsed.get("choice") or "").strip().upper()
            score = 1 if choice == right_letter else 0
            detail = {
                "judge": judge_name,
                "model_id": getattr(judge, "model_id", judge_name),
                "attempt": attempt,
                "choices": [f"{chr(65 + index)}. {value}" for index, value in enumerate(choices)],
                "right_letter": right_letter,
                "model_choice": choice,
                "score": None,
                "reason": str(parsed.get("reason") or ""),
                "raw_response": raw,
            }
            if len(choice) == 1 and choice in valid_letters:
                vote = score
                detail["score"] = score
            else:
                errors.append(f"{judge_name}:invalid_choice:{choice!r}")
            details.append(detail)
        except Exception as exc:
            err_text = str(exc).strip() or type(exc).__name__
            errors.append(f"{judge_name}:{err_text}")
            if vote is None and attempt < max_attempts:
                lowered = err_text.lower()
                if any(marker in lowered for marker in _TRANSIENT_ERROR_MARKERS):
                    backoff = min(8.0, 0.5 * (2 ** min(attempt - 1, 4)))
        if backoff > 0:
            await asyncio.sleep(backoff)

    return {
        "judge": judge_name,
        "model_id": getattr(judge, "model_id", judge_name),
        "sample_id": sample_id,
        "rubric_id": rubric.rubric_id,
        "output_sha256": output_sha256,
        "crop_rubric_audio": bool(crop_rubric_audio),
        "vote": vote,
        "exhausted": vote is None,
        "attempts": attempt,
        "attempts_detail": details,
        "errors": errors,
    }


@dataclass
class _RubricTask:
    sample_index: int
    sample_id: str
    item: dict[str, Any]
    rubric: Rubric
    completion_status: str
    output: Path | None
    fingerprint: dict[str, Any]
    has_prediction: bool
    missing_sources: list[str] = field(default_factory=list)
    audio_paths: list[Path] = field(default_factory=list)
    audio_labels: list[str] = field(default_factory=list)
    audio_prep_error: str | None = None


def _discover_all_samples(
    options: Options,
    selected: list[dict[str, Any]],
) -> tuple[str, dict[str, Path], dict[str, str], dict[str, Path | None]]:
    outputs: dict[str, Path] = {}
    completion_statuses: dict[str, str] = {}
    task_dirs: dict[str, Path | None] = {}

    if options.submission_dir is not None:
        manifest, outputs = load_submission(options.submission_dir, options.manifest)
        for item in selected:
            sid = item["raw"]["id"]
            completion_statuses[sid] = "submission"
            task_dirs[sid] = None
        return str(manifest), outputs, completion_statuses, task_dirs

    assert options.watch_runs_dir is not None
    runs_dir = options.watch_runs_dir.resolve()
    pending = {item["raw"]["id"]: item for item in selected}
    last_discovery = time.monotonic()

    while pending:
        newly_found = []
        for sid, item in sorted(pending.items()):
            tdir = runs_dir / item["raw"]["modality"] / sid
            discovered = _read_agent_report(tdir)
            if discovered is None:
                continue
            status, output = discovered
            completion_statuses[sid] = status
            task_dirs[sid] = tdir
            if output is not None:
                outputs[sid] = output
            newly_found.append(sid)
        for sid in newly_found:
            pending.pop(sid)
        if newly_found:
            last_discovery = time.monotonic()
        if not pending:
            break
        if options.watch_timeout is None:
            missing_preview = sorted(pending)[:5]
            raise RuntimeError(
                f"{len(pending)} selected sample(s) do not have completed Agent reports in {runs_dir}: "
                f"{missing_preview} (pass --watch-timeout to wait)"
            )
        if time.monotonic() - last_discovery >= options.watch_timeout:
            raise TimeoutError(
                f"Timed out waiting for {len(pending)} Agent sample(s) after {options.watch_timeout:g}s"
            )
        time.sleep(options.poll_interval)

    return str(runs_dir), outputs, completion_statuses, task_dirs


def _prepare_tasks(
    options: Options,
    selected: list[dict[str, Any]],
    outputs: dict[str, Path],
    completion_statuses: dict[str, str],
    task_dirs: dict[str, Path | None],
) -> list[_RubricTask]:
    metadata_root = options.metadata.resolve().parent
    segments_root = options.metrics_output_dir.resolve() / "audio_segments"
    tasks: list[_RubricTask] = []

    for sample_index, item in enumerate(selected):
        sample_id = item["raw"]["id"]
        output = outputs.get(sample_id)
        tdir = task_dirs.get(sample_id)
        completion_status = completion_statuses[sample_id]
        fingerprint = _output_fingerprint(output, tdir)
        rubrics = parse_rubrics(item["rubric_values"])
        audio_map = _input_audio_map(item, metadata_root)
        if output is not None:
            audio_map["output"] = output
        segment_cache: dict[Any, Path] = {}
        sample_seg_dir = segments_root / f"{sample_index:06d}"

        for rubric in rubrics:
            if output is None:
                tasks.append(_RubricTask(
                    sample_index=sample_index,
                    sample_id=sample_id,
                    item=item,
                    rubric=rubric,
                    completion_status=completion_status,
                    output=None,
                    fingerprint=fingerprint,
                    has_prediction=False,
                ))
                continue
            sources = referenced_sources(rubric)
            missing_sources = [src for src in sources if src not in audio_map]
            try:
                paths, labels = prepare_rubric_audio(
                    rubric,
                    audio_map,
                    sample_seg_dir,
                    segment_cache,
                    crop_rubric_audio=options.crop_rubric_audio,
                )
            except Exception as exc:
                tasks.append(_RubricTask(
                    sample_index=sample_index,
                    sample_id=sample_id,
                    item=item,
                    rubric=rubric,
                    completion_status=completion_status,
                    output=output,
                    fingerprint=fingerprint,
                    has_prediction=True,
                    missing_sources=missing_sources,
                    audio_prep_error=f"audio_preparation_error: {exc}",
                ))
            else:
                tasks.append(_RubricTask(
                    sample_index=sample_index,
                    sample_id=sample_id,
                    item=item,
                    rubric=rubric,
                    completion_status=completion_status,
                    output=output,
                    fingerprint=fingerprint,
                    has_prediction=True,
                    missing_sources=missing_sources,
                    audio_paths=paths,
                    audio_labels=labels,
                ))
    return tasks


async def _run_judge_stage(
    judge_name: str,
    judge_factory: Callable[[], Any],
    tasks: list[_RubricTask],
    *,
    output_dir: Path,
    concurrency: int,
    max_attempts: int,
    timeout: float,
    crop_rubric_audio: bool,
    resume: bool,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    ckpt_path = _checkpoint_path(output_dir, judge_name)
    results = _load_judge_checkpoint(ckpt_path, crop_rubric_audio=crop_rubric_audio) if resume else {}

    votable = [t for t in tasks if t.has_prediction and t.audio_prep_error is None]
    todo = [
        t for t in votable
        if _vote_key(t.sample_id, t.rubric.rubric_id, t.fingerprint.get("output_sha256")) not in results
    ]

    reused = len(votable) - len(todo)
    print(
        f"[eval-v2:{judge_name}] total_votable={len(votable)} | reused={reused} | todo={len(todo)}",
        file=sys.stderr,
        flush=True,
    )
    if not todo:
        return results

    judge = judge_factory()
    t0 = time.monotonic()
    completed = 0
    valid_votes = 0
    ckpt_lock = asyncio.Lock()

    try:
        warmup = getattr(judge, "warmup", None)
        if warmup is not None:
            print(f"[eval-v2:{judge_name}] Starting resident worker...", file=sys.stderr, flush=True)
            await warmup()
            print(
                f"[eval-v2:{judge_name}] Worker ready in {time.monotonic() - t0:.1f}s.",
                file=sys.stderr,
                flush=True,
            )

        sem = asyncio.Semaphore(max(1, concurrency))

        async def run_one(task: _RubricTask) -> None:
            nonlocal completed, valid_votes
            async with sem:
                rec = await _single_judge_vote(
                    judge,
                    judge_name,
                    task.sample_id,
                    task.rubric,
                    task.audio_paths,
                    task.audio_labels,
                    max_attempts=max_attempts,
                    timeout=timeout,
                    output_sha256=task.fingerprint.get("output_sha256"),
                    crop_rubric_audio=crop_rubric_audio,
                )
            key = _vote_key(task.sample_id, task.rubric.rubric_id, task.fingerprint.get("output_sha256"))
            async with ckpt_lock:
                results[key] = rec
                _append_checkpoint_record(ckpt_path, rec)
                completed += 1
                if rec.get("vote") is not None:
                    valid_votes += 1
                if completed % 10 == 0 or completed == len(todo):
                    elapsed = time.monotonic() - t0
                    rate = completed / max(elapsed, 1e-6)
                    print(
                        f"[eval-v2:{judge_name}] {completed}/{len(todo)} done "
                        f"(valid={valid_votes}, {rate:.2f} rubrics/s, elapsed={elapsed:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )

        if concurrency <= 1:
            for task in todo:
                await run_one(task)
        else:
            await asyncio.gather(*(run_one(task) for task in todo))
    finally:
        close = getattr(judge, "aclose", None)
        if close is not None:
            print(f"[eval-v2:{judge_name}] Closing judge and releasing resources...", file=sys.stderr, flush=True)
            await close()

    return results


def _build_rubric_rows(
    tasks: list[_RubricTask],
    votes_by_judge: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
    judge_order: Sequence[str] = DEFAULT_JUDGE_ORDER,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        base: dict[str, Any] = {
            "evaluation_version": EVALUATION_VERSION,
            "sample_index": task.sample_index,
            "sample_id": task.sample_id,
            "complexity": task.item["raw"]["complexity"],
            "modality": task.item["raw"]["modality"],
            "operations": json.loads(task.item["raw"].get("operations") or "[]"),
            "has_prediction": task.has_prediction,
            "completion_status": task.completion_status,
            **task.fingerprint,
            "rubric_id": task.rubric.rubric_id,
            "category": task.rubric.category,
            "question": task.rubric.question,
            "right_choice": task.rubric.right_choice,
        }
        if not task.has_prediction:
            base.update({
                "scores": [],
                "judge_votes": {j: None for j in judge_order},
                "judge_models": {},
                "score": 0,
                "attempts": 0,
                "attempts_detail": [],
                "errors": ["missing_prediction"],
            })
        elif task.audio_prep_error is not None:
            base.update({
                "missing_audio_sources": task.missing_sources,
                "audio_map": {},
                "scores": [],
                "judge_votes": {j: None for j in judge_order},
                "judge_models": {},
                "score": 0,
                "attempts": 0,
                "attempts_detail": [],
                "errors": [task.audio_prep_error],
            })
        else:
            key = _vote_key(task.sample_id, task.rubric.rubric_id, task.fingerprint.get("output_sha256"))
            votes: list[int] = []
            judge_votes: dict[str, int | None] = {}
            judge_models: dict[str, str] = {}
            attempts_detail: list[dict[str, Any]] = []
            errors: list[str] = []
            total_attempts = 0
            for jname in judge_order:
                rec = votes_by_judge.get(jname, {}).get(key)
                if rec is None:
                    judge_votes[jname] = None
                    errors.append(f"{jname}:missing_vote")
                    continue
                v = rec.get("vote")
                judge_votes[jname] = v
                if rec.get("model_id"):
                    judge_models[jname] = str(rec["model_id"])
                if v is not None:
                    votes.append(int(v))
                total_attempts += int(rec.get("attempts") or 0)
                attempts_detail.extend(rec.get("attempts_detail") or [])
                errors.extend(rec.get("errors") or [])

            majority_threshold = len(judge_order) / 2.0
            base.update({
                "missing_audio_sources": task.missing_sources,
                "audio_map": {label: str(path) for label, path in zip(task.audio_labels, task.audio_paths)},
                "scores": votes,
                "judge_votes": judge_votes,
                "judge_models": judge_models,
                "score": 1 if sum(votes) > majority_threshold else 0,
                "attempts": total_attempts,
                "attempts_detail": attempts_detail,
                "errors": errors,
            })
        rows.append(base)
    rows.sort(key=lambda row: (row["sample_index"], int(row["rubric_id"][1:])))
    return rows


def build_per_sample_v2(
    rows: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    outputs: dict[str, Path],
    judge_order: Sequence[str] = DEFAULT_JUDGE_ORDER,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["sample_id"], []).append(row)

    result: list[dict[str, Any]] = []
    for item in selected:
        sample_id = item["raw"]["id"]
        if sample_id not in grouped:
            continue
        sample_rows = grouped[sample_id]
        if_values = [row["score"] for row in sample_rows if row["category"] == "Instruction Following"]
        cr_values = [row["score"] for row in sample_rows if row["category"] == "Consistency"]

        per_judge: dict[str, dict[str, float | int | None]] = {}
        for jname in judge_order:
            j_if = [
                int((row.get("judge_votes") or {}).get(jname) or 0)
                for row in sample_rows
                if row["category"] == "Instruction Following"
            ]
            j_cr = [
                int((row.get("judge_votes") or {}).get(jname) or 0)
                for row in sample_rows
                if row["category"] == "Consistency"
            ]
            j_all = [int((row.get("judge_votes") or {}).get(jname) or 0) for row in sample_rows]
            per_judge[jname] = {
                "IFR": sum(j_if) / len(j_if) if j_if else None,
                "CR": sum(j_cr) / len(j_cr) if j_cr else None,
                "EMR": 1 if j_all and all(v == 1 for v in j_all) else 0,
            }

        result.append({
            "sample_id": sample_id,
            "complexity": item["raw"]["complexity"],
            "modality": item["raw"]["modality"],
            "completion_status": sample_rows[0]["completion_status"],
            "has_prediction": sample_id in outputs,
            "edited_audio_path": str(outputs[sample_id]) if sample_id in outputs else None,
            "output_sha256": sample_rows[0].get("output_sha256"),
            "report_sha256": sample_rows[0].get("report_sha256"),
            "IFR": sum(if_values) / len(if_values) if if_values else None,
            "CR": sum(cr_values) / len(cr_values) if cr_values else None,
            "EMR": 1 if sample_rows and all(row["score"] == 1 for row in sample_rows) else 0,
            "per_judge": per_judge,
        })
    return result


def build_metrics_v2(
    per_sample: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    options: Options,
    expected_samples: int,
    judge_order: Sequence[str] = DEFAULT_JUDGE_ORDER,
) -> dict[str, Any]:
    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    per_judge_metrics: dict[str, dict[str, Any]] = {}
    for jname in judge_order:
        j_ifr = [
            float(entry["per_judge"][jname]["IFR"])
            for entry in per_sample
            if entry["per_judge"][jname]["IFR"] is not None
        ]
        j_cr = [
            float(entry["per_judge"][jname]["CR"])
            for entry in per_sample
            if entry["per_judge"][jname]["CR"] is not None
        ]
        j_emr = [float(entry["per_judge"][jname]["EMR"]) for entry in per_sample]
        valid_count = sum(
            1 for row in rows
            if row.get("has_prediction") and (row.get("judge_votes") or {}).get(jname) is not None
        )
        per_judge_metrics[jname] = {
            "IFR": mean(j_ifr),
            "CR": mean(j_cr),
            "EMR": mean(j_emr),
            "valid_votes": valid_count,
        }

    predicted_rows = [row for row in rows if row.get("has_prediction")]
    full_3_votes = [row for row in predicted_rows if len(row.get("scores") or []) == len(judge_order)]
    unanimous = sum(1 for row in full_3_votes if sum(row["scores"]) in (0, len(judge_order)))
    split = len(full_3_votes) - unanimous

    return {
        "evaluation_version": EVALUATION_VERSION,
        "judges": list(judge_order),
        "judge_models": {
            "qwen3-omni": options.qwen_model,
            "moss-audio": options.moss_checkpoint.name,
            "audio-flamingo": options.af_checkpoint.name,
        },
        "samples": len(per_sample),
        "expected_samples": expected_samples,
        "crop_rubric_audio": options.crop_rubric_audio,
        "finished": len(per_sample) == expected_samples,
        "predicted_samples": sum(bool(value["has_prediction"]) for value in per_sample),
        "zero_scored_samples": sum(not value["has_prediction"] for value in per_sample),
        "rubrics": len(rows),
        "complexity": list(options.complexities) or ["all"],
        "modality": list(options.modalities) or ["all"],
        "rubrics_with_missing_audio_sources": sum(bool(value.get("missing_audio_sources")) for value in rows),
        "IFR": mean([float(value["IFR"]) for value in per_sample if value["IFR"] is not None]),
        "CR": mean([float(value["CR"]) for value in per_sample if value["CR"] is not None]),
        "EMR": mean([float(value["EMR"]) for value in per_sample]),
        "per_judge_metrics": per_judge_metrics,
        "vote_agreement": {
            "predicted_rubrics": len(predicted_rows),
            "complete_3_vote_rubrics": len(full_3_votes),
            "unanimous": unanimous,
            "split": split,
            "unanimous_rate": (unanimous / len(full_3_votes)) if full_3_votes else None,
        },
    }


def _write_reports_v2(
    options: Options,
    headers: list[str],
    selected: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    outputs: dict[str, Path],
    source: str,
    judge_order: Sequence[str] = DEFAULT_JUDGE_ORDER,
) -> dict[str, Any]:
    per_sample = build_per_sample_v2(rows, selected, outputs, judge_order=judge_order)
    metrics = build_metrics_v2(per_sample, rows, options, len(selected), judge_order=judge_order)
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
            "evaluation_version": EVALUATION_VERSION,
            "IFR": sample["IFR"],
            "CR": sample["CR"],
            "EMR": sample["EMR"],
            "per_judge": sample["per_judge"],
            "completion_status": sample["completion_status"],
            "rubrics": [
                {
                    "rubric_id": row["rubric_id"],
                    "score": row["score"],
                    "votes": row["scores"],
                    "judge_votes": row["judge_votes"],
                    "errors": row["errors"],
                }
                for row in by_sample[sample_id]
            ],
        }
        metadata_values = [
            int(item["raw"][header]) if header in {"num_messages", "num_audios", "num_rubrics"}
            and item["raw"].get(header) else item["raw"].get(header, "")
            for header in headers
        ]
        excel_rows.append([
            *metadata_values,
            str(outputs[sample_id]) if sample_id in outputs else "",
            json.dumps(compact, ensure_ascii=False, separators=(",", ":")),
        ])
    write_xlsx(
        output_dir / "evaluation.xlsx",
        [*headers, "edited_audio_path", "3model_judgment"],
        excel_rows,
    )
    return {**metrics, "output_dir": str(output_dir)}


async def evaluate(
    options: Options,
    *,
    judge_factories: dict[str, Callable[[], Any]] | None = None,
) -> dict[str, Any]:
    """Run Version 2 3-model voting evaluation."""
    if options.max_attempts_per_judge < 1:
        raise ValueError("max_attempts_per_judge must be positive")
    if (options.submission_dir is None) == (options.watch_runs_dir is None):
        raise ValueError("choose exactly one of --submission-dir or --watch-runs-dir")

    headers, all_items = load_metadata(options.metadata)
    selected = select_items(all_items, options)
    source, outputs, completion_statuses, task_dirs = _discover_all_samples(options, selected)
    tasks = _prepare_tasks(options, selected, outputs, completion_statuses, task_dirs)

    output_dir = options.metrics_output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    factories = dict(judge_factories or {})
    if "qwen3-omni" not in factories:
        factories["qwen3-omni"] = lambda: QwenOmniJudge(
            base_urls=options.qwen_base_urls,
            model=options.qwen_model,
            timeout=options.timeout,
            api_key=load_api_key(options.qwen_api_key_env, options.qwen_api_key_file),
        )
    if "moss-audio" not in factories:
        factories["moss-audio"] = lambda: MossAudioJudge(
            python_bin=options.moss_python,
            checkpoint=options.moss_checkpoint,
            repo_dir=options.moss_repo,
            device=options.moss_device,
            enable_time_marker=options.moss_enable_time_marker,
            startup_timeout=options.startup_timeout,
            timeout=options.timeout,
            temperature=options.temperature,
            max_new_tokens=options.max_new_tokens,
        )
    if "audio-flamingo" not in factories:
        factories["audio-flamingo"] = lambda: AudioFlamingoJudge(
            python_bin=options.af_python,
            checkpoint=options.af_checkpoint,
            device=options.af_device,
            startup_timeout=options.startup_timeout,
            timeout=options.timeout,
            temperature=options.temperature,
            max_new_tokens=options.max_new_tokens,
        )

    votes_by_judge: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}

    async def run_qwen() -> dict[tuple[str, str, str], dict[str, Any]]:
        return await _run_judge_stage(
            "qwen3-omni",
            factories["qwen3-omni"],
            tasks,
            output_dir=output_dir,
            concurrency=options.qwen_concurrency,
            max_attempts=options.max_attempts_per_judge,
            timeout=options.timeout,
            crop_rubric_audio=options.crop_rubric_audio,
            resume=options.resume,
        )

    async def run_gpu_stages() -> tuple[
        dict[tuple[str, str, str], dict[str, Any]],
        dict[tuple[str, str, str], dict[str, Any]],
    ]:
        # Sequential GPU residency: MOSS-Audio first (closes & frees 100% VRAM), then Audio-Flamingo.
        moss_votes = await _run_judge_stage(
            "moss-audio",
            factories["moss-audio"],
            tasks,
            output_dir=output_dir,
            concurrency=1,
            max_attempts=options.max_attempts_per_judge,
            timeout=options.timeout,
            crop_rubric_audio=options.crop_rubric_audio,
            resume=options.resume,
        )
        af_votes = await _run_judge_stage(
            "audio-flamingo",
            factories["audio-flamingo"],
            tasks,
            output_dir=output_dir,
            concurrency=1,
            max_attempts=options.max_attempts_per_judge,
            timeout=options.timeout,
            crop_rubric_audio=options.crop_rubric_audio,
            resume=options.resume,
        )
        return moss_votes, af_votes

    if options.overlap_qwen_with_gpu:
        qwen_task = asyncio.create_task(run_qwen())
        gpu_task = asyncio.create_task(run_gpu_stages())
        try:
            qwen_votes, (moss_votes, af_votes) = await asyncio.gather(qwen_task, gpu_task)
        except BaseException:
            for t in (qwen_task, gpu_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(qwen_task, gpu_task, return_exceptions=True)
            raise
    else:
        qwen_votes = await run_qwen()
        moss_votes, af_votes = await run_gpu_stages()

    votes_by_judge["qwen3-omni"] = qwen_votes
    votes_by_judge["moss-audio"] = moss_votes
    votes_by_judge["audio-flamingo"] = af_votes

    rows = _build_rubric_rows(tasks, votes_by_judge, judge_order=DEFAULT_JUDGE_ORDER)
    return _write_reports_v2(
        options,
        headers,
        selected,
        rows,
        outputs,
        source,
        judge_order=DEFAULT_JUDGE_ORDER,
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--submission-dir", type=Path, help="Static submission directory containing JSONL manifest.")
    source.add_argument("--watch-runs-dir", type=Path, help="Agent run directory containing <modality>/<id>/report.json.")
    parser.add_argument("--metrics-output-dir", "--output-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--id", dest="sample_ids", action="append", default=[])
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--complexity", action="append", choices=COMPLEXITIES, default=[])
    parser.add_argument("--modality", action="append", choices=MODALITIES, default=[])

    parser.add_argument("--qwen-base-urls", default="https://api.siliconflow.cn/v1")
    parser.add_argument("--qwen-model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--qwen-api-key-env", default="QWEN_CAPTIONER_API_KEY")
    parser.add_argument(
        "--qwen-api-key-file",
        type=Path,
        default=Path("/mnt/data4/zhangjunan/workspace/wanglu/.secrets/qwen_captioner_api_key"),
    )
    parser.add_argument("--qwen-concurrency", type=int, default=6)

    parser.add_argument("--moss-python", type=Path, default=DEFAULT_MOSS_PYTHON)
    parser.add_argument("--moss-checkpoint", type=Path, default=DEFAULT_MOSS_CHECKPOINT)
    parser.add_argument("--moss-repo", type=Path, default=DEFAULT_MOSS_REPO)
    parser.add_argument("--moss-device", default="cuda:0")
    parser.add_argument("--moss-time-marker", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--af-python", type=Path, default=DEFAULT_AF_PYTHON)
    parser.add_argument("--af-checkpoint", type=Path, default=DEFAULT_AF_CHECKPOINT)
    parser.add_argument("--af-device", default="cuda:0")

    parser.add_argument("--max-attempts-per-judge", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--poll-interval", type=float, default=10.0)
    parser.add_argument("--watch-timeout", type=float, default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--crop-rubric-audio", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overlap-qwen-with-gpu", action=argparse.BooleanOptionalAction, default=True)


def options_from_args(args: argparse.Namespace) -> Options:
    return Options(
        metrics_output_dir=args.metrics_output_dir,
        metadata=args.metadata,
        submission_dir=args.submission_dir,
        manifest=args.manifest,
        watch_runs_dir=args.watch_runs_dir,
        sample_ids=tuple(args.sample_ids),
        selection_file=args.selection_file,
        complexities=tuple(args.complexity),
        modalities=tuple(args.modality),
        qwen_base_urls=tuple(v.strip() for v in args.qwen_base_urls.split(",") if v.strip()),
        qwen_model=args.qwen_model,
        qwen_api_key_env=args.qwen_api_key_env,
        qwen_api_key_file=args.qwen_api_key_file,
        qwen_concurrency=args.qwen_concurrency,
        moss_python=args.moss_python,
        moss_checkpoint=args.moss_checkpoint,
        moss_repo=args.moss_repo,
        moss_device=args.moss_device,
        moss_enable_time_marker=args.moss_time_marker,
        af_python=args.af_python,
        af_checkpoint=args.af_checkpoint,
        af_device=args.af_device,
        max_attempts_per_judge=args.max_attempts_per_judge,
        timeout=args.timeout,
        startup_timeout=args.startup_timeout,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        poll_interval=args.poll_interval,
        watch_timeout=args.watch_timeout,
        limit=args.limit,
        crop_rubric_audio=args.crop_rubric_audio,
        resume=args.resume,
        overlap_qwen_with_gpu=args.overlap_qwen_with_gpu,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Version 2 MMAE evaluation: 3-model voting (Qwen3-Omni + MOSS-Audio + Audio-Flamingo)."
    )
    add_arguments(parser)
    try:
        result = asyncio.run(evaluate(options_from_args(parser.parse_args(argv))))
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
