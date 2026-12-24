#!/usr/bin/env python3
"""Summarize Phase 1 experiment outputs (quality + cost + mechanism + task-family stats)."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EVAL_SUITE_DIR = Path("/root/autodl-tmp/eval-suite")
if str(EVAL_SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_SUITE_DIR))

from evaluation.task_metrics import build_task_metrics
from evaluation.task_types import classify_task

DEFAULT_EXPS = [
    "ref_official_baseline",
    "exp1_v1_aligned",
    "exp1b_v1_aligned",
    "exp3_v2_single_qwen",
    "exp4_v2_post_only",
    "exp5_v2_full",
]


def load_metadata(metadata_path: Path) -> dict[str, dict]:
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row["id"].strip(): row for row in csv.DictReader(f)}


def parse_trace_ref_baseline(results_dir: Path, selected_ids: list[str]) -> dict[str, dict]:
    samples: dict[str, dict] = {}
    for sid in selected_ids:
        trace_path = results_dir / "traces" / f"{sid}.json"
        tool_counts: Counter[str] = Counter()
        engine_calls = 0
        steps_count = 0
        status = "missing"
        if trace_path.is_file():
            tr = json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))
            for st in tr.get("steps") or []:
                if st.get("stage") == "tool":
                    steps_count += 1
                    t = str(st.get("tool") or "unknown")
                    tool_counts[t] += 1
                    engine_calls += 1
            status = "error" if tr.get("error") else ("completed" if (results_dir / "audio" / f"{sid}.wav").is_file() else "failed")
        samples[sid] = {
            "status": status,
            "has_output": (results_dir / "audio" / f"{sid}.wav").is_file(),
            "engine_calls": engine_calls,
            "tool_calls": sum(tool_counts.values()),
            "tool_counts": dict(tool_counts),
            "worker_count": 0,
            "worker_success": 0,
            "moss_calls": 0,
            "qwen_calls": 0,
            "reviewed_counts": {"moss": {}, "qwen": {}},
            "listener_completed": 0,
            "listener_degraded": 0,
            "duration_sec": None,
        }
    return samples


def _parse_one_agent_sample(args_tuple: tuple[Path, str, str]) -> tuple[str, dict]:
    results_dir, sid, mod = args_tuple
    sdir = (results_dir / mod / sid).resolve()
    rep_path = sdir / "report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8", errors="replace")) if rep_path.is_file() else {}
    status = str(rep.get("status") or ("completed" if (sdir / "output.wav").is_file() else "missing"))
    has_output = (sdir / "output.wav").is_file() and (sdir / "output.wav").stat().st_size > 0

    tool_counts: Counter[str] = Counter()
    engine_attempts = 0
    moss_calls = 0
    qwen_calls = 0
    reviewed_moss: Counter[str] = Counter()
    reviewed_qwen: Counter[str] = Counter()
    listener_completed = 0
    listener_degraded = 0
    worker_dirs = sorted(sdir.glob("turns/*/workers/call_*"))
    worker_success = 0

    event_files: list[Path] = []
    for pat in (
        "events/*.json",
        "turns/*/events/*.json",
        "turns/*/workers/call_*/events/*.json",
        "turns/*/workers/call_*/turns/*/events/*.json",
    ):
        event_files.extend(sdir.glob(pat))

    for ef in event_files:
        try:
            ev = json.loads(ef.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        act = ev.get("action")
        det = ev.get("details") or {}
        if act == "tool_started":
            tname = str(det.get("name") or "unknown")
            tool_counts[tname] += 1
        elif act == "engine_attempt":
            engine_attempts += 1
        elif act == "reviewed":
            exp_name = str(det.get("expert") or "")
            judg = str(det.get("judgment") or "unknown")
            if exp_name == "moss":
                moss_calls += 1
                reviewed_moss[judg] += 1
            elif exp_name == "qwen":
                qwen_calls += 1
                reviewed_qwen[judg] += 1
        elif act == "listener_completed":
            listener_completed += 1
        elif act == "listener_degraded":
            listener_degraded += 1

    for wdir in worker_dirs:
        ctx_files = sorted(wdir.glob("turns/*/context.json"))
        if ctx_files:
            try:
                ctx = json.loads(ctx_files[-1].read_text(encoding="utf-8", errors="replace"))
                if ctx.get("status") == "success":
                    worker_success += 1
            except Exception:
                pass

    if tool_counts.get("moss_transcribe", 0) > 0 and moss_calls == 0:
        moss_calls = tool_counts["moss_transcribe"]

    duration_sec = None
    dsh_ev = sdir / "logs" / "dsh-events.jsonl"
    if dsh_ev.is_file():
        ts_list = []
        for line in dsh_ev.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj.get("timestamp"), (int, float)):
                    ts_list.append(float(obj["timestamp"]))
            except Exception:
                pass
        if len(ts_list) >= 2:
            duration_sec = round(max(ts_list) - min(ts_list), 2)

    if engine_attempts == 0:
        ops_file = sdir / "operations.jsonl"
        if ops_file.is_file():
            for line in ops_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if row.get("tool") not in ("dsp_apply", "run_python", None):
                        engine_attempts += 1
                except Exception:
                    pass

    return sid, {
        "status": status,
        "has_output": has_output,
        "engine_calls": engine_attempts,
        "tool_calls": sum(tool_counts.values()),
        "tool_counts": dict(tool_counts),
        "worker_count": len(worker_dirs),
        "worker_success": worker_success,
        "moss_calls": moss_calls,
        "qwen_calls": qwen_calls,
        "reviewed_counts": {"moss": dict(reviewed_moss), "qwen": dict(reviewed_qwen)},
        "listener_completed": listener_completed,
        "listener_degraded": listener_degraded,
        "duration_sec": duration_sec,
    }


def parse_agent_results(results_dir: Path, selected_ids: list[str], meta: dict[str, dict]) -> dict[str, dict]:
    tasks = [(results_dir, sid, meta[sid]["modality"]) for sid in selected_ids]
    samples: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=24) as pool:
        for sid, info in pool.map(_parse_one_agent_sample, tasks):
            samples[sid] = info
    return samples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", type=Path, default=EVAL_SUITE_DIR / "results")
    p.add_argument("--scores-root", type=Path, default=EVAL_SUITE_DIR / "scores")
    p.add_argument("--selection-file", type=Path, default=EVAL_SUITE_DIR / "selection_holdout100.json")
    p.add_argument("--metadata", type=Path, default=Path("/root/autodl-tmp/MMAE/metadata.csv"))
    p.add_argument("--out-csv", type=Path, default=EVAL_SUITE_DIR / "phase1_summary.csv")
    p.add_argument("--out-json", type=Path, default=EVAL_SUITE_DIR / "phase1_summary.json")
    args = p.parse_args()

    selected_ids: list[str] = json.loads(args.selection_file.read_text(encoding="utf-8"))["selected_ids"]
    meta = load_metadata(args.metadata)

    # Build task_records once for task_metrics.json
    task_records = []
    for sid in selected_ids:
        row = meta[sid]
        ops = json.loads(row.get("operations") or "[]")
        task_records.append({
            "sample_id": sid,
            "modality": row["modality"],
            "complexity": row["complexity"],
            "instruction": row["instruction"],
            "operations": ops,
            "task_type": classify_task(row["instruction"], ops),
        })

    exp_names = [
        p.name for p in sorted(args.results_root.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ] if args.results_root.is_dir() else []
    order = {name: i for i, name in enumerate(DEFAULT_EXPS)}
    exp_names.sort(key=lambda n: (order.get(n, 99), n))

    csv_rows = []
    full_summary: dict[str, dict] = {}

    for exp in exp_names:
        rdir = args.results_root / exp
        sdir = args.scores_root / exp

        metrics_path = sdir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        ps_path = sdir / "per_sample.json"
        ps_list = json.loads(ps_path.read_text(encoding="utf-8")) if ps_path.is_file() else []
        judge_samples = {str(item["sample_id"]): item for item in ps_list}

        # Write task_metrics.json into scores/<exp>/task_metrics.json
        if judge_samples:
            tm = build_task_metrics(task_records, judge_samples)
            (sdir / "task_metrics.json").write_text(
                json.dumps(tm, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        if (rdir / "traces").is_dir() and not (rdir / "sound").is_dir():
            sample_stats = parse_trace_ref_baseline(rdir, selected_ids)
        else:
            sample_stats = parse_agent_results(rdir, selected_ids, meta)

        n = len(sample_stats)
        completed = sum(1 for s in sample_stats.values() if s["has_output"])
        delegated = sum(1 for s in sample_stats.values() if s["worker_count"] > 0)
        mean_eng = statistics.mean([s["engine_calls"] for s in sample_stats.values()]) if n else 0.0
        mean_tools = statistics.mean([s["tool_calls"] for s in sample_stats.values()]) if n else 0.0
        mean_moss = statistics.mean([s["moss_calls"] for s in sample_stats.values()]) if n else 0.0
        mean_qwen = statistics.mean([s["qwen_calls"] for s in sample_stats.values()]) if n else 0.0
        mean_workers = statistics.mean([s["worker_count"] for s in sample_stats.values()]) if n else 0.0
        durs = [s["duration_sec"] for s in sample_stats.values() if s["duration_sec"] is not None]
        mean_dur = statistics.mean(durs) if durs else None

        par_path = rdir / "parallel_summary.json"
        wall_sec = None
        if par_path.is_file():
            try:
                wall_sec = json.loads(par_path.read_text(encoding="utf-8")).get("wall_seconds")
            except Exception:
                pass

        agg_tools: Counter[str] = Counter()
        agg_moss_j: Counter[str] = Counter()
        agg_qwen_j: Counter[str] = Counter()
        tot_lis_ok = 0
        tot_lis_deg = 0
        for s in sample_stats.values():
            agg_tools.update(s["tool_counts"])
            agg_moss_j.update(s["reviewed_counts"]["moss"])
            agg_qwen_j.update(s["reviewed_counts"]["qwen"])
            tot_lis_ok += s["listener_completed"]
            tot_lis_deg += s["listener_degraded"]

        csv_rows.append({
            "experiment": exp,
            "samples": n,
            "completed": completed,
            "EMR": round(float(metrics["EMR"]), 4) if metrics.get("EMR") is not None else "",
            "IFR": round(float(metrics["IFR"]), 4) if metrics.get("IFR") is not None else "",
            "CR": round(float(metrics["CR"]), 4) if metrics.get("CR") is not None else "",
            "delegated_samples": delegated,
            "mean_workers": round(mean_workers, 3),
            "mean_tool_calls": round(mean_tools, 3),
            "mean_engine_calls": round(mean_eng, 3),
            "mean_moss_calls": round(mean_moss, 3),
            "mean_qwen_calls": round(mean_qwen, 3),
            "wall_seconds": wall_sec if wall_sec is not None else "",
        })

        full_summary[exp] = {
            "experiment": exp,
            "samples": n,
            "completed": completed,
            "zero_scored_samples": metrics.get("zero_scored_samples"),
            "EMR": metrics.get("EMR"),
            "IFR": metrics.get("IFR"),
            "CR": metrics.get("CR"),
            "delegated_samples": delegated,
            "mean_workers": round(mean_workers, 3),
            "mean_tool_calls": round(mean_tools, 3),
            "mean_engine_calls": round(mean_eng, 3),
            "mean_moss_calls": round(mean_moss, 3),
            "mean_qwen_calls": round(mean_qwen, 3),
            "mean_sample_duration_sec": round(mean_dur, 2) if mean_dur is not None else None,
            "wall_seconds": wall_sec,
            "tool_counts": dict(agg_tools.most_common()),
            "moss_judgments": dict(agg_moss_j),
            "qwen_judgments": dict(agg_qwen_j),
            "listener_completed": tot_lis_ok,
            "listener_degraded": tot_lis_deg,
            "per_sample_exec": sample_stats,
        }

    if csv_rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    args.out_json.write_text(json.dumps(full_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(csv_rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
