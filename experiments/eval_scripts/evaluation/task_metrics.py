"""Sample macro averages by task family for selected, already evaluated tasks."""
from __future__ import annotations

from collections import defaultdict
import math


def build_task_metrics(tasks: list[dict], judge_samples: dict[str, dict]) -> dict:
    def summarize(records: list[dict]) -> dict:
        ids = [str(task["sample_id"]) for task in records]
        evaluated = [sample_id for sample_id in ids if sample_id in judge_samples]
        result = {
            "samples": len(ids), "evaluated_samples": len(evaluated),
            "unevaluated_samples": len(ids) - len(evaluated),
            "sample_ids": ids, "evaluated_sample_ids": evaluated,
            "metric_sample_counts": {},
        }
        for metric in ("IFR", "CR", "EMR"):
            values = [judge_samples[sample_id].get(metric) for sample_id in evaluated]
            values = [float(value) for value in values if isinstance(value, (int, float))
                      and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1]
            result[metric] = sum(values) / len(values) if values else None
            result["metric_sample_counts"][metric] = len(values)
        return result

    grouped: dict[str, list[dict]] = defaultdict(list)
    for task in tasks:
        grouped[task["task_type"]].append(task)
    return {
        "schema_version": 1,
        "aggregation": "sample_macro_average",
        "score_range": [0, 1],
        "description": "按任务类型对已评估样本逐样本取算术平均；未评估样本不计零，各指标忽略 null/无效值。已评估的无输出样本按原有分数计入。",
        "sources": ["metrics/per_sample.json", "report-tasks.json"],
        "overall": summarize(tasks),
        "by_task_type": {task_type: summarize(records) for task_type, records in sorted(grouped.items())},
    }
