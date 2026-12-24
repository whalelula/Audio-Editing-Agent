#!/usr/bin/env python3
"""Deep trajectory & systemic-bug auditor for MMAE experiments."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def get_msg_text(d: dict) -> str:
    msg = d.get("message") if isinstance(d.get("message"), dict) else d
    c = msg.get("content")
    if isinstance(c, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c or "")


def audit_experiment(results_dir: Path, scores_dir: Path | None, recent_n: int = 8) -> int:
    if not results_dir.exists():
        print(f"[AUDIT] results_dir does not exist yet: {results_dir}")
        return 0

    tool_calls = Counter()
    tool_ok = Counter()
    tool_errors = defaultdict(list)  # tool -> [(sample, snippet)]
    fallback_events = []
    fail_delegations = []
    budget_exhaustions = []
    api_errors = []
    sample_summaries = []

    sample_dirs = []
    for mod_dir in sorted(results_dir.iterdir()):
        if not mod_dir.is_dir() or mod_dir.name.startswith(".") or mod_dir.name == "trajectory_view":
            continue
        for sdir in sorted(mod_dir.iterdir()):
            if sdir.is_dir():
                sample_dirs.append((mod_dir.name, sdir))

    completed_outputs = 0
    for mod, sdir in sample_dirs:
        sid = sdir.name
        label = f"{mod}/{sid}"
        has_output = (sdir / "output.wav").is_file()
        if has_output:
            completed_outputs += 1
        dsh_dir = sdir / ".dsh"
        sessions = sorted(dsh_dir.rglob("session*.jsonl"), key=lambda p: p.stat().st_mtime) if dsh_dir.exists() else []
        s_tools = Counter()
        s_errs = []
        latest_mtime = max((p.stat().st_mtime for p in sessions), default=sdir.stat().st_mtime)

        # Check turn context for moss_transcript_fallback events
        for ctx_p in sdir.rglob("events.jsonl"):
            for line in ctx_p.read_text(errors="ignore").splitlines():
                if "moss_transcript_fallback" in line:
                    fallback_events.append((label, line[:220]))

        for sp in sessions:
            id_to_name = {}
            for line in sp.read_text(errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                t = o.get("type")
                d = o.get("data") if isinstance(o.get("data"), dict) else o
                if t == "tool/call":
                    cid = d.get("callId") or d.get("toolCallId") or d.get("id")
                    nm = d.get("name") or d.get("tool") or d.get("toolName") or "unknown"
                    if cid:
                        id_to_name[cid] = nm
                    tool_calls[nm] += 1
                    s_tools[nm] += 1
                elif t == "tool/result":
                    msg = d.get("message") if isinstance(d.get("message"), dict) else d
                    cid = msg.get("toolCallId") or (msg.get("source") or {}).get("callId")
                    nm = id_to_name.get(cid, "unknown")
                    txt = get_msg_text(d).replace("\n", " ")
                    is_err = False
                    if nm == "moss_transcribe":
                        if '"segments"' in txt and '"error"' not in txt[:120] and "HTTP 500" not in txt and "HTTP 400" not in txt:
                            tool_ok[nm] += 1
                        else:
                            is_err = True
                    elif nm in ("AuK-edit-tool", "AuK-generate-tool", "StableAudio-edit-tool", "StableAudio-generate-tool", "ACEStep-edit-tool", "ACEStep-generate-tool"):
                        if ("HTTP 4" in txt[:220] or "HTTP 5" in txt[:220] or '"status":"tool_failed"' in txt or '"status": "tool_failed"' in txt or '"status":"pre_failed"' in txt or "Error:" in txt[:40]):
                            is_err = True
                        else:
                            tool_ok[nm] += 1
                    elif nm == "sam-separation-tool":
                        if '"target_id"' in txt or '"residual_id"' in txt:
                            tool_ok[nm] += 1
                        else:
                            is_err = True
                    elif nm == "ask_listener_experts":
                        if "Error:" in txt[:40] or '"qwen_error"' in txt or "HTTP 4" in txt[:120] or "HTTP 5" in txt[:120]:
                            is_err = True
                        else:
                            tool_ok[nm] += 1
                    elif nm == "fail_delegation":
                        fail_delegations.append((label, txt[:220]))
                    elif nm == "delegate_audio_edit":
                        if "exhausted its" in txt:
                            budget_exhaustions.append((label, txt[:200]))
                        if "402" in txt or "invalid JSON" in txt or "HTTP 500" in txt or "HTTP 400" in txt:
                            api_errors.append((label, txt[:220]))
                        if '"status":"success"' in txt or '"status": "success"' in txt:
                            tool_ok[nm] += 1
                    else:
                        if txt.startswith("Error:") or "HTTP 500" in txt[:120]:
                            is_err = True
                        else:
                            tool_ok[nm] += 1

                    if is_err:
                        snip = txt[:240]
                        tool_errors[nm].append((label, snip))
                        s_errs.append(f"{nm}: {snip[:120]}")

        sample_summaries.append({
            "label": label,
            "done": has_output,
            "sessions": len(sessions),
            "tools": dict(s_tools),
            "errs": s_errs,
            "mtime": latest_mtime,
        })

    print("=" * 90)
    print(f"TRAJECTORY AUDIT: {results_dir.name}")
    print(f"  Sample dirs seen: {len(sample_dirs)} | output.wav completed: {completed_outputs}")
    print("-" * 90)
    print("TOOL HEALTH SUMMARY (calls / ok / errors):")
    for nm in sorted(tool_calls.keys()):
        print(f"  {nm:28s}: calls={tool_calls[nm]:4d} | ok={tool_ok[nm]:4d} | errs={len(tool_errors[nm]):4d}")

    alerts = []
    if tool_errors["moss_transcribe"]:
        n_500 = sum(1 for _, s in tool_errors["moss_transcribe"] if "HTTP 500" in s or "Invalid inference arguments" in s)
        if n_500:
            alerts.append(f"CRITICAL: moss_transcribe HTTP 500 / Invalid inference arguments x{n_500}")
        else:
            alerts.append(f"WARN: moss_transcribe errors x{len(tool_errors['moss_transcribe'])}")
    for auk_t in ("AuK-edit-tool", "AuK-generate-tool"):
        if tool_errors[auk_t]:
            alerts.append(f"WARN/CRITICAL: {auk_t} errors x{len(tool_errors[auk_t])}")
    if tool_errors["sam-separation-tool"]:
        alerts.append(f"WARN: sam-separation-tool errors x{len(tool_errors['sam-separation-tool'])}")
    if api_errors:
        alerts.append(f"WARN: delegate/API errors x{len(api_errors)}")

    print("-" * 90)
    if alerts:
        print("SYSTEMIC ALERTS:")
        for a in alerts:
            print(f"  [!] {a}")
    else:
        print("SYSTEMIC ALERTS: NONE (all monitored tools healthy so far)")

    if any(tool_errors.values()):
        print("-" * 90)
        print("DETAILED TOOL ERRORS (up to 15):")
        shown = 0
        for nm, items in sorted(tool_errors.items()):
            for lbl, snip in items[:5]:
                print(f"  [{nm}] {lbl}: {snip}")
                shown += 1
                if shown >= 15:
                    break

    if fallback_events:
        print(f"MOSS->LISTENER FALLBACK EVENTS ({len(fallback_events)}):")
        for lbl, sn in fallback_events[:5]:
            print(f"  {lbl}: {sn}")
    if fail_delegations:
        print(f"FAIL_DELEGATION ({len(fail_delegations)}):")
        for lbl, sn in fail_delegations[:6]:
            print(f"  {lbl}: {sn}")
    if budget_exhaustions:
        print(f"WORKER STEP BUDGET EXHAUSTIONS ({len(budget_exhaustions)}):")
        for lbl, sn in budget_exhaustions[:6]:
            print(f"  {lbl}: {sn}")

    # Check runner.log & scorer.log errors
    runner_log = results_dir / "runner.log"
    if runner_log.is_file():
        lines = runner_log.read_text(errors="ignore").splitlines()
        bad = [l for l in lines if any(k in l for k in ("ERROR", "Traceback", "402", "FAILED", "failed"))]
        print("-" * 90)
        print(f"RUNNER.LOG: {len(lines)} lines | error-like lines: {len(bad)}")
        for l in lines[-6:]:
            print(f"  {l[:180]}")

    # Check qwen3-omni live scorer metrics
    if scores_dir and scores_dir.exists():
        print("-" * 90)
        mp = scores_dir / "metrics.json"
        if mp.is_file():
            m = json.loads(mp.read_text(errors="ignore"))
            overall = m.get("overall") or m
            print("QWEN3-OMNI LIVE SCORER:", json.dumps({
                k: overall.get(k) for k in ("evaluated_samples", "total_samples", "IFR", "CR", "EMR", "ifr", "cr", "emr", "finished")
                if k in overall or k in m
            }, ensure_ascii=False), "| top_keys:", list(m.keys())[:10])
        else:
            rp = scores_dir / "results.jsonl"
            n_r = len(rp.read_text(errors="ignore").splitlines()) if rp.is_file() else 0
            print(f"QWEN3-OMNI LIVE SCORER: metrics.json pending | results.jsonl lines={n_r}")
        slog = scores_dir / "scorer.log"
        if slog.is_file():
            slines = slog.read_text(errors="ignore").splitlines()
            for l in slines[-4:]:
                print(f"  [scorer] {l[:180]}")

    # Recent samples
    print("-" * 90)
    print(f"RECENT {recent_n} SAMPLES:")
    for item in sorted(sample_summaries, key=lambda x: x["mtime"], reverse=True)[:recent_n]:
        st = "DONE" if item["done"] else "RUN "
        print(f"  [{st}] {item['label']} (sessions={item['sessions']}) tools={item['tools']}")
        for e in item["errs"][:2]:
            print(f"       ERR: {e}")

    return 2 if any(a.startswith("CRITICAL:") for a in alerts) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--scores-dir", default=None)
    ap.add_argument("--recent", type=int, default=8)
    args = ap.parse_args()
    sys.exit(audit_experiment(Path(args.results_dir), Path(args.scores_dir) if args.scores_dir else None, args.recent))
