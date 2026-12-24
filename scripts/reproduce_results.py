#!/usr/bin/env python3
"""
One-command reproduction of all benchmark tables (Table 1, Table 2, Table 3)
and judge-agreement statistics reported in the CSC5051 Final Report:
"Does an Expert Multi-Modal Subagent Improve Performance of Audio Editing Agent?"

Usage:
    python scripts/reproduce_results.py
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCORES_DIR = REPO_ROOT / "experiments" / "benchmark_scores"

COMPLEXITY_ORDER = [
    "single",
    "multi-part",
    "multi-instruction",
    "multi-audio",
    "multi-round",
    "multi-hop",
]
MODALITY_ORDER = ["speech", "music", "sound", "mixed"]


def bootstrap_se(values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    mean = sum(values) / n
    means = [sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_boot)]
    se = math.sqrt(sum((x - mean) ** 2 for x in means) / n_boot)
    return mean * 100.0, se * 100.0


def load_gemini_per_sample(jsonl_path: Path) -> tuple[dict[str, dict], dict[str, tuple[str, str]]]:
    by_sample: dict[str, list[dict]] = defaultdict(list)
    meta: dict[str, tuple[str, str]] = {}
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = str(row["sample_id"])
            by_sample[sid].append(row)
            meta[sid] = (row["complexity"], row["modality"])

    per_sample: dict[str, dict] = {}
    for sid, rubrics in sorted(by_sample.items()):
        if_scores = [float(r["score"]) for r in rubrics if "consist" not in r["category"].lower()]
        cr_scores = [float(r["score"]) for r in rubrics if "consist" in r["category"].lower()]
        all_scores = [float(r["score"]) for r in rubrics]
        per_sample[sid] = {
            "EMR": 1.0 if all(s >= 0.5 for s in all_scores) else 0.0,
            "IFR": sum(if_scores) / len(if_scores) if if_scores else None,
            "CR": sum(cr_scores) / len(cr_scores) if cr_scores else None,
        }
    return per_sample, meta


def aggregate(per_sample: dict[str, dict], meta: dict[str, tuple[str, str]]) -> dict:
    emrs, ifrs, crs = [], [], []
    by_comp: dict[str, list] = defaultdict(list)
    by_mod: dict[str, list] = defaultdict(list)
    for sid, v in sorted(per_sample.items()):
        emr = float(v["EMR"])
        ifr = float(v["IFR"]) if v.get("IFR") is not None else None
        cr = float(v["CR"]) if v.get("CR") is not None else None
        emrs.append(emr)
        if ifr is not None:
            ifrs.append(ifr)
        if cr is not None:
            crs.append(cr)
        comp, mod = meta[sid]
        mod_grp = mod if mod in ("speech", "music", "sound") else "mixed"
        by_comp[comp].append((emr, ifr, cr))
        by_mod[mod_grp].append((emr, ifr, cr))

    def pack(items: list) -> tuple[float, float, float]:
        ae = sum(x[0] for x in items) / len(items) * 100.0
        ai = [x[1] for x in items if x[1] is not None]
        ac = [x[2] for x in items if x[2] is not None]
        return ae, sum(ai) / len(ai) * 100.0, sum(ac) / len(ac) * 100.0

    return {
        "n": len(per_sample),
        "EMR": bootstrap_se(emrs),
        "IFR": bootstrap_se(ifrs),
        "CR": bootstrap_se(crs),
        "by_comp": {c: pack(by_comp[c]) for c in COMPLEXITY_ORDER},
        "by_mod": {m: pack(by_mod[m]) for m in MODALITY_ORDER},
    }


def sample_agreement(q_dict: dict[str, dict], g_dict: dict[str, dict]) -> tuple[float, float]:
    sids = sorted(q_dict)
    n = len(sids)
    agree = sum(1 for s in sids if (q_dict[s]["EMR"] >= 0.5) == (g_dict[s]["EMR"] >= 0.5))
    q_pos = sum(1 for s in sids if q_dict[s]["EMR"] >= 0.5) / n
    g_pos = sum(1 for s in sids if g_dict[s]["EMR"] >= 0.5) / n
    po = agree / n
    pe = q_pos * g_pos + (1.0 - q_pos) * (1.0 - g_pos)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    return po * 100.0, kappa


def main() -> None:
    if not SCORES_DIR.exists():
        raise SystemExit(f"Scores directory not found: {SCORES_DIR}")

    q_corr = json.loads((SCORES_DIR / "qwen_ref_exp1b_exp1_corrected_human50.json").read_text(encoding="utf-8"))
    q_exp11_rows = json.loads((SCORES_DIR / "qwen_exp11_per_sample.json").read_text(encoding="utf-8"))
    q_per_sample = {
        "Official Baseline (ref)": q_corr["ref_official_baseline"],
        "Method v1 (exp1b)": q_corr["exp1b_v1_aligned"],
        "Method v2 (exp11)": {x["sample_id"]: x for x in q_exp11_rows},
    }

    g_files = {
        "Official Baseline (ref)": "results_hydrogen_low_r1_ref_official_baseline.jsonl",
        "Method v1 (exp1b)": "results_hydrogen_low_r1_exp1b_v1_aligned.jsonl",
        "Method v2 (exp11)": "results_hydrogen_low_r1_exp11_worker_python_post_gate_fix.jsonl",
    }
    g_per_sample: dict[str, dict] = {}
    meta: dict[str, tuple[str, str]] = {}
    for name, fname in g_files.items():
        g_per_sample[name], meta = load_gemini_per_sample(SCORES_DIR / fname)

    print("=" * 94)
    print("TABLE 1: Held-out Benchmark (n=50, 473 corrected rubrics) — EMR / IFR / CR (% ± bootstrap SE)")
    print("=" * 94)
    print(f"{'Method':26s} | {'Qwen3-Omni (EMR/IFR/CR)':28s} | {'Gemini4-H (EMR/IFR/CR)':28s} | Agree / Kappa")
    print("-" * 94)
    q_agg, g_agg = {}, {}
    for name in g_files:
        q_agg[name] = aggregate(q_per_sample[name], meta)
        g_agg[name] = aggregate(g_per_sample[name], meta)
        ag, kap = sample_agreement(q_per_sample[name], g_per_sample[name])
        qa, ga = q_agg[name], g_agg[name]
        qs = f"{qa['EMR'][0]:4.1f}±{qa['EMR'][1]:3.1f} / {qa['IFR'][0]:4.1f} / {qa['CR'][0]:4.1f}"
        gs = f"{ga['EMR'][0]:4.1f}±{ga['EMR'][1]:3.1f} / {ga['IFR'][0]:4.1f} / {ga['CR'][0]:4.1f}"
        print(f"{name:26s} | {qs:28s} | {gs:28s} | {ag:5.1f}% / {kap:.3f}")

    for judge_label, agg_map in [("Qwen3-Omni", q_agg), ("Gemini4-Hydrogen", g_agg)]:
        print("\n" + "=" * 94)
        print(f"TABLE 2 ({judge_label}): Breakdown by Task Complexity — EMR / IFR / CR (%)")
        print("=" * 94)
        for name in g_files:
            parts = [f"{c}: {agg_map[name]['by_comp'][c][0]:4.1f}/{agg_map[name]['by_comp'][c][1]:4.1f}/{agg_map[name]['by_comp'][c][2]:4.1f}" for c in COMPLEXITY_ORDER]
            print(f"{name:24s} | " + " | ".join(parts))

        print("\n" + "=" * 94)
        print(f"TABLE 3 ({judge_label}): Breakdown by Audio Modality — EMR / IFR / CR (%)")
        print("=" * 94)
        for name in g_files:
            parts = [f"{m}: {agg_map[name]['by_mod'][m][0]:4.1f}/{agg_map[name]['by_mod'][m][1]:4.1f}/{agg_map[name]['by_mod'][m][2]:4.1f}" for m in MODALITY_ORDER]
            print(f"{name:24s} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
