"""Offline HTML listening reports for persisted Agent batch results (stdlib only)."""
from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import quote

from evaluation.report_scores import load_judge_results, render_judge_score
from evaluation.report_overview import render_overview
from evaluation.report_process import render_process_trace
from evaluation.report_summary import render_process_summary
from evaluation.task_metrics import build_task_metrics
from evaluation.task_types import classify_task


STYLE = """
:root { color-scheme: light; font-family: Inter, system-ui, sans-serif; }
body { margin: 0; background: #f4f6f8; color: #17202a; }
main { padding: 24px; }
h1 { margin: 0 0 6px; font-size: 24px; }
.summary { margin: 0 0 20px; color: #52606d; }
.table-wrap { overflow-x: auto; background: white; border: 1px solid #dfe3e8; border-radius: 10px; }
table { border-collapse: collapse; min-width: 2850px; width: 100%; }
th, td { border-bottom: 1px solid #e6e9ed; border-right: 1px solid #eef0f2; padding: 12px; vertical-align: top; text-align: left; }
th { position: sticky; top: 0; background: #eef4fb; z-index: 1; font-size: 13px; }
td:nth-child(1) { width: 190px; }
td:nth-child(2), td:nth-child(3), td:nth-child(7) { width: 280px; }
td:nth-child(4) { width: 300px; }
td:nth-child(5) { width: 580px; }
td:nth-child(6), td:nth-child(8) { width: 430px; }
audio { width: 260px; }
.audio-item { margin-bottom: 14px; }
.audio-label { font-weight: 650; margin-bottom: 5px; }
.path { color: #6b7280; font-size: 11px; overflow-wrap: anywhere; }
.instruction { padding: 9px; background: #f7f9fb; border-left: 3px solid #4d7cfe; margin-bottom: 10px; white-space: pre-wrap; }
.process-summary { padding-left: 22px; font-size: 13px; line-height: 1.55; overflow-wrap: anywhere; }
.process-summary > li { margin: 12px 0; }
.process-summary p { margin: 4px 0; white-space: pre-wrap; }
.summary-list { padding-left: 18px; }
.summary-list li { margin: 6px 0; }
.process-trace { font-size: 13px; line-height: 1.5; }
.trace-note { color: #52606d; }
.decision-round { border-left: 3px solid #9ab7e7; padding: 10px 0 4px 12px; margin: 14px 0; }
.decision-round > summary { overflow-wrap: anywhere; }
.round-route { display: block; margin: 4px 0 0 16px; font-size: 12px; color: #52606d; }
.trace-input, .trace-next { color: #52606d; margin: 8px 0; overflow-wrap: anywhere; }
.trace-label { font-weight: 650; margin: 8px 0 4px; }
.trace-excerpt { white-space: pre-wrap; overflow-wrap: anywhere; background: #f7f9fb; padding: 8px; }
.trace-route { background: #eaf1fc; padding: 8px; margin: 10px 0; overflow-wrap: anywhere; }
.trace-tool { border-top: 1px dashed #d8dde3; padding: 8px 0; }
.step { margin: 10px 0; padding-top: 8px; border-top: 1px dashed #d8dde3; }
.badge { font-size: 11px; border-radius: 10px; padding: 2px 7px; background: #e5e7eb; }
.badge.completed { color: #166534; background: #dcfce7; }
.badge.failed { color: #991b1b; background: #fee2e2; }
details { margin-top: 6px; }
summary { cursor: pointer; color: #2855a6; }
pre { max-height: 360px; overflow: auto; padding: 9px; background: #111827; color: #e5e7eb; border-radius: 6px; white-space: pre-wrap; overflow-wrap: anywhere; }
.missing { color: #9a3412; }
.timing { margin-top: 8px; color: #52606d; font-size: 12px; }
.task-type { display: inline-block; margin: 8px 0; padding: 3px 7px; background: #e8eefb; border-radius: 5px; font-size: 12px; }
.score { display: grid; gap: 6px; margin-bottom: 10px; }
.score > div { display: flex; gap: 12px; align-items: baseline; }
.score span { min-width: 38px; }
.score small { color: #52606d; }
.toolbar { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin: 18px 0; }
input, select, button { font: inherit; padding: 8px 12px; border: 1px solid #bbc6d4; border-radius: 6px; background: white; }
.toolbar input { min-width: 250px; }
.toolbar button { cursor: pointer; }
.method { color: #52606d; font-size: 13px; }
.overview { overflow-wrap: anywhere; font-size: 13px; line-height: 1.5; }
.overview p { margin: 0 0 10px; }
.overview-adopted, .overview-criteria { padding-left: 20px; }
.overview li { margin-bottom: 14px; }
.overview-evaluation { margin-top: 16px; border-top: 1px dashed #d8dde3; padding-top: 10px; }
.overview-playback { color: #52606d; font-size: 12px; }
.report-warning { margin: 12px 0; padding: 10px; color: #9a3412; background: #fff7ed; border: 1px solid #fdba74; border-radius: 6px; }
tr[hidden] { display: none !important; }
"""


FILTER_SCRIPT = """
(function () {
function initializeReport() {
const rows = Array.from(document.querySelectorAll('#batch-samples > tbody > tr[data-sample-id]'));
const selects = [
    ['status', 'status-filter'],
].map(([field, id]) => [field, document.getElementById(id)]).filter(([, el]) => Boolean(el));
const search = document.getElementById('search');
const shown = document.getElementById('shown');
const integrity = document.getElementById('report-integrity');
const expected = Number(document.querySelector('meta[name="batch-report-samples"]').content);
const complete = Boolean(document.getElementById('report-complete')) && rows.length === expected;
if (!complete) {
    integrity.hidden = false;
    integrity.textContent = `报告文件不完整：已加载 ${rows.length} / ${expected} 个样本。请等待文件同步完成后刷新，或重新生成报告；当前筛选仅针对已加载的样本。`;
}
const searchable = rows.map(row => row.textContent.toLowerCase());
function applyFilters() {
    let count = 0;
    const query = search.value.trim().toLowerCase();
    rows.forEach((row, index) => {
        row.hidden = Boolean(selects.some(([field, select]) => select.value && row.dataset[field] !== select.value)
            || (query && !searchable[index].includes(query)));
        if (!row.hidden) count++;
    });
    shown.textContent = `显示 ${count} / ${rows.length}`;
}
selects.forEach(([, select]) => select.addEventListener('change', applyFilters));
search.addEventListener('input', applyFilters);
document.getElementById('reset-filters').addEventListener('click', () => {
    selects.forEach(([, select]) => { select.value = ''; });
    search.value = '';
    applyFilters();
});
applyFilters();
}
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initializeReport, { once: true });
} else {
    initializeReport();
}
})();
"""


def _write_html_report(destination: Path, html: str, expected_samples: int) -> None:
    """Validate complete bytes, prefer atomic publication, and support locked Windows files."""
    if (html.count('<tr data-sample-id=') != expected_samples
            or 'id="report-complete"' not in html or not html.rstrip().endswith('</html>')):
        raise ValueError("Refusing to publish an incomplete batch HTML report")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
                                         prefix=".report-", suffix=".html.tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(html)
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.read_bytes() != html.encode("utf-8"):
            raise OSError("Batch HTML report verification failed after writing")
        try:
            temporary.replace(destination)
        except PermissionError as exc:
            # Windows editors can allow writes while denying delete/rename.
            # Avoid opening with "w", which truncates before the verified bytes
            # are ready; write the complete staged artifact through that handle.
            if os.name != "nt" or getattr(exc, "winerror", None) not in {5, 32} or not destination.is_file():
                raise
            with destination.open("r+b") as handle:
                previous_size = os.fstat(handle.fileno()).st_size
                payload = html.encode("utf-8")
                handle.write(payload)
                if len(payload) < previous_size:
                    handle.truncate()
                handle.flush()
                os.fsync(handle.fileno())
            if destination.read_bytes() != payload:
                raise OSError("Batch HTML report verification failed after replacing a locked file")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue  # A truncated last record must not hide earlier evidence.
        if isinstance(value, dict):
            records.append(value)
    return records


def _details(label: str, value: Any) -> str:
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return f"<details><summary>{escape(label)}</summary><pre>{escape(content)}</pre></details>"


def _missing(label: str) -> str:
    return f'<div class="missing">{escape(label)}</div>'


def _badge(status: str) -> str:
    style = "completed" if status == "completed" else "failed" if status in {
        "failed", "agent_error", "incomplete", "uncertain", "cancelled",
    } else ""
    return f'<span class="badge {style}">{escape(status)}</span>'


def _audio(root: Path, path: Path | None, label: str, *, fragment: str = "") -> str:
    if path is None or not path.is_file():
        return _missing(f"{label}：音频文件缺失或尚未生成")
    relative = Path(os.path.relpath(path, root)).as_posix()
    return (
        f'<div class="audio-item"><div class="audio-label">{escape(label)}</div>'
        f'<audio controls preload="none" src="{escape(quote(relative, safe="/") + fragment)}"></audio>'
        f'<div class="path">{escape(relative)}</div></div>'
    )


def _local_path(task_dir: Path, stored: str | None, fallback: str | None = None) -> Path | None:
    """Rebase stored absolute paths when a run was copied from another machine."""
    if fallback and (task_dir / fallback).is_file():
        return task_dir / fallback
    if not stored:
        return None
    normalized = str(stored).replace("\\", "/")
    parts = normalized.split("/")
    if task_dir.name in parts:
        index = len(parts) - 1 - parts[::-1].index(task_dir.name)
        local = task_dir.joinpath(*parts[index + 1:])
        if local.is_file():
            return local
    path = Path(normalized)
    return path if path.is_absolute() else task_dir / path


def _events(directory: Path) -> list[dict[str, Any]]:
    return [record for path in sorted(directory.glob("*.json")) if (record := _json(path))]


def _steps(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for event in events:
        action, details = event.get("action"), event.get("details", {})
        if action == "tool_started":
            steps.append({"name": details.get("name", "unknown"),
                          "request_parameters": details.get("arguments", {}), "status": "running"})
        elif action in {"tool_finished", "tool_failed"}:
            step = next((item for item in reversed(steps)
                         if item["name"] == details.get("name") and item["status"] == "running"), None)
            if step is None:
                step = {"name": details.get("name", "unknown")}
                steps.append(step)
            step.update(status="completed" if action == "tool_finished" else "failed")
            step.update({key: details[key] for key in ("seconds", "error") if key in details})
    return steps


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _row(root: Path, sample_id: str, task_dir: Path, outcome: dict,
         metadata: dict, saved_seconds: Any, judge_sample: dict | None,
         judge_rubrics: list[dict], *, offline: bool = False) -> tuple[str, float | None, dict]:
    report, project = _json(task_dir / "report.json"), _json(task_dir / "project.json")
    turn_id = report.get("turn_id")
    contexts = [task_dir / "turns" / turn_id] if turn_id else sorted((task_dir / "turns").glob("turn_*"))
    contexts = [path for path in contexts if path.is_dir()]
    context = _json(contexts[-1] / "context.json") if contexts else {}
    turn_events = [event for directory in contexts for event in _events(directory / "events")]
    project_events = _events(task_dir / "events")
    # Modern records live under turns; older projects persisted tool events at the root.
    steps = _steps(turn_events) or _steps(project_events)
    all_operations = _jsonl(task_dir / "operations.jsonl")
    operations = all_operations
    if turn_id:
        operations = [op for op in operations if op.get("turn_id", turn_id) == turn_id]
    logs = _jsonl(task_dir / "logs" / "dsh-events.jsonl")
    calls = [event for event in logs if event.get("type") == "tool/call"]

    seconds = float(saved_seconds) if _number(saved_seconds) and saved_seconds >= 0 else None
    if seconds is None:
        starts = [event.get("time") for event in turn_events if event.get("action") == "turn_started"]
        start = context.get("started_at") or (starts[0] if starts else None)
        ends = [event.get("time") for event in project_events
                if event.get("action") in {"turn_committed", "turn_rolled_back"}
                and (not turn_id or event.get("details", {}).get("turn_id") == turn_id)]
        if _number(start) and ends and _number(ends[-1]) and ends[-1] >= start:
            seconds = ends[-1] - start

    status = outcome.get("status") or report.get("status") or "pending"
    identity = f'<code>{escape(sample_id)}</code><div>{_badge(status)}</div>'
    identity += f'<div class="timing">Agent：{seconds:.2f}s</div>' if seconds is not None else _missing("Agent 计时未记录")

    assets = project.get("assets", {})
    sources = []
    for key, label in (("original_sample_id", "source audio 1"), ("reference_sample_id", "reference audio 2")):
        asset_id = project.get(key)
        if asset_id:
            asset = assets.get(asset_id, {})
            sources.append(_audio(root, _local_path(task_dir, asset.get("file_path"), f"assets/{asset_id}.wav"), label))
    if not sources and metadata.get("audio_files"):
        sources = [_audio(root, Path(value), f"source audio {index}")
                   for index, value in enumerate(metadata["audio_files"], 1)]
    source = "".join(sources) or _missing("输入音频尚未导入或记录缺失")
    stored_output = report.get("output_path") or outcome.get("output_path")
    output = (_audio(root, _local_path(task_dir, stored_output, "output.wav"), f"output ({status})")
              if stored_output else _missing(f"{status}：无交付音频"))

    instruction = report.get("instruction") or context.get("instruction") or metadata.get("instruction", "")
    task_type = classify_task(instruction, metadata.get("operations"))
    identity += f'<div class="task-type">{escape(task_type)}</div>'
    process = f'<div class="instruction">{escape(instruction)}</div>' if instruction else _missing("指令未记录或样本待运行")
    renders = {row["render_id"]: row for row in context.get("renders", []) if row.get("render_id")}

    def comparison_audio(identity, region, label):
        if identity in renders or identity.startswith("render_"):
            path = _local_path(task_dir, renders.get(identity, {}).get("path"), f"renders/{identity}.wav")
        else:
            path = _local_path(task_dir, assets.get(identity, {}).get("file_path"), f"assets/{identity}.wav")
        fragment = ""
        if region:
            start, end = region.get("start_seconds"), region.get("end_seconds")
            duration = region.get("source_duration_seconds")
            if _number(start) and _number(end) and (start > 0 or (_number(duration) and end < duration)):
                fragment = f"#t={start:.9f},{end:.9f}"
                label += f"（{start:.3f}–{end:.3f} 秒）"
        return _audio(root, path, label, fragment=fragment)

    process += render_process_summary(task_dir, logs, turn_id, context, report, operations,
                                      comparison_audio, offline=offline)
    process += '<details><summary>Process · 原始执行记录</summary>'
    process += render_process_trace(task_dir, logs, turn_id) + "</details>"
    process += '<details><summary>执行步骤与模型有效参数（交叉核对）</summary>'

    remaining = list(enumerate(operations))
    intermediate = []
    tool_details = []
    for index, step in enumerate(steps, 1):
        match = next((entry for entry in remaining if entry[1].get("tool") == step["name"]), None)
        operation = match[1] if match is not None else None
        if match is not None:
            remaining.remove(match)
            step = {**step, "effective_model_parameters": operation.get("parameters", {})}
        process += f'<div class="step"><strong>{index}. {escape(step["name"])}</strong> {_badge(step["status"])}'
        if _number(step.get("seconds")):
            process += f' · {step["seconds"]:.2f}s'
        if "request_parameters" in step:
            process += _details("步骤参数", step["request_parameters"])
        if operation is not None:
            process += _details("模型有效参数", operation.get("parameters", {}))
        if step.get("error"):
            process += _details("错误", step["error"])
        process += "</div>"
        tool_details.append(_details(f'工具: {step["name"]}', step))

    for index, operation in enumerate(operations, 1):
        tool = str(operation.get("tool", "unknown"))
        if any(position == index - 1 for position, _ in remaining):
            process += f'<div class="step"><strong>{index}. {escape(tool)}</strong>（operation record）'
            process += _details("模型有效参数", operation.get("parameters", {})) + "</div>"
            tool_details.append(_details(f"工具: {tool}（operation record）", operation))
        for label, asset_id in operation.get("outputs", {}).items():
            asset = assets.get(asset_id, {}) if isinstance(asset_id, str) else {}
            if isinstance(asset_id, str):
                intermediate.append(_audio(root, _local_path(task_dir, asset.get("file_path"), f"assets/{asset_id}.wav"),
                                           f"{index}. {tool} / {label}"))
    if not steps and operations:
        process += _missing("步骤事件缺失；operation records 仅覆盖成功的模型/DSP 操作，无法还原各次调用的请求参数与耗时")
    process += "</details>"
    comparison_prompts=[]
    for context_path in sorted((task_dir/'turns').glob('turn_*/context.json')):
        for comparison in _json(context_path).get('comparisons',[]):
            field = ('assessment_checklist' if 'assessment_checklist' in comparison else
                     'prompt_enhancement' if 'prompt_enhancement' in comparison else 'criteria')
            if field in comparison:
                comparison_prompts.append(dict(comparison_id=comparison.get('comparison_id'),
                    checklist={field: comparison[field]},
                    pair_prompts=[dict(stage=stage,candidates=row.get('candidates'),
                                      prepared_criteria=row.get('prepared_criteria'),
                                      assessment_prompt=row.get('assessment_prompt'))
                                  for stage in ('instruction_quality','consistency')
                                  for row in comparison.get(stage,[])]))
    if comparison_prompts:process += _details("Comparison assessment prompts",comparison_prompts)
    for field in ("agent_selection","score_summaries","selected_score","assessments","forced_output","force_reason","limitations","quality_verified"):
        if field in report:
            process += _details(field, report[field])
    if report.get("summary"):
        process += _details("执行摘要", report["summary"])
    for field in ("reason", "error"):
        if report.get(field) or outcome.get(field):
            process += _details(field, report.get(field) or outcome[field])
    if operations:
        process += _details("完整 operation records", operations)

    counts = Counter(event.get("name", "unknown") for event in calls) if calls else Counter(step["name"] for step in steps)
    if counts:
        tools = _details("全部 tool 调用计数" if calls else "已记录步骤调用计数（Controller 日志缺失）", dict(sorted(counts.items())))
    else:
        tools = _missing("完整工具调用计数缺失")
    for name, count in sorted(Counter(event.get("name", "unknown") for event in calls).items()):
        if not any(step["name"] == name for step in steps):
            label = f"内置工具: {name}" if name in {"skill", "todo_write"} else f"工具调用: {name}（无步骤参数记录）"
            tools += _details(label, {
                "calls": count, "request_parameters": "Controller event 未持久化参数或步骤记录缺失",
            })
    tools += "".join(tool_details)
    if not counts and operations:
        tools += _details("成功 operation 计数（不等于全部 tool 调用）", dict(Counter(op.get("tool", "unknown") for op in operations)))
    score = render_judge_score(judge_sample, judge_rubrics, status)
    overview = render_overview(judge_sample, judge_rubrics, operations=operations,
                               steps=steps, report=report, status=status, project=project,
                               context=context, calls=calls, provenance_operations=all_operations)
    cells = [identity, source, output, score, overview, process,
             "".join(intermediate) or _missing("无中间音频记录"), tools]
    emr_value = judge_sample.get("EMR") if judge_sample else None
    emr_filter = str(int(emr_value)) if _number(emr_value) and emr_value in (0, 1) else ""
    modality = escape(metadata.get("modality") or "unknown", quote=True)
    complexity = escape(metadata.get("complexity") or "unknown", quote=True)
    forced = report.get("forced_output")
    forced_output = "true" if forced is True else "false" if forced is False else "unknown"
    row = (f'<tr data-sample-id="{escape(sample_id, quote=True)}" data-status="{escape(status, quote=True)}" '
           f'data-task-type="{escape(task_type, quote=True)}" '
           f'data-modality="{modality}" data-complexity="{complexity}" data-emr="{emr_filter}" '
           f'data-forced-output="{forced_output}">'
           + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    task_metadata = {**metadata, "sample_id": sample_id, "instruction": instruction, "task_type": task_type}
    return row, seconds, task_metadata


def generate_batch_report(output_dir: Path, *, batch_result: dict | None = None,
                          selected: list[dict] | None = None, offline: bool = False) -> Path:
    """Build report.html from saved evidence and cache Chinese report text."""
    root = Path(output_dir).resolve()
    result = batch_result if batch_result is not None else _json(root / "batch-results.json")
    selection = _json(root / "batch-selection.json")
    outcomes = {str(item["id"]): item for item in result.get("results", [])}
    selected_ids = result.get("selected_ids") or selection.get("selected_ids") or list(outcomes)
    if not selected_ids:
        raise ValueError(f"No selected samples found in {root}")
    projects = {path.parent.name: path.parent for pattern in ("*/report.json", "*/*/report.json")
                for path in root.glob(pattern) if not any(part.startswith(".") for part in path.relative_to(root).parts)}
    requested = _json(root / "requested-samples.json")
    modality_by_id = requested.get("modality_by_id", {})
    saved_tasks = _json(root / "report-tasks.json")
    metadata = {str(item["sample_id"]): item for item in saved_tasks.get("tasks", [])}
    for item in selected or []:
        raw = item["raw"]
        metadata[str(raw["id"])] = {
            "instruction": raw.get("instruction", ""), "modality": raw.get("modality"),
            "complexity": raw.get("complexity"), "operations": raw.get("operations", []),
            "audio_files": [str(Path(result.get("dataset_dir", "")) / value) for value in item.get("audio_files", [])],
        }
    timing = _json(root / "timing-summary.json").get("durations_seconds", {})
    judge_samples, judge_rubrics = load_judge_results(root / "metrics")
    rows, durations, statuses = [], [], Counter()
    task_records = []
    for sample_id in map(str, selected_ids):
        item = dict(metadata.get(sample_id, {}))
        judge_sample = judge_samples.get(sample_id)
        scored_metadata = judge_sample or {}
        project_dir = projects.get(sample_id)
        item["modality"] = (item.get("modality") or scored_metadata.get("modality")
                            or modality_by_id.get(sample_id) or (project_dir.parent.name if project_dir else None))
        item["complexity"] = item.get("complexity") or scored_metadata.get("complexity")
        task_dir = project_dir or root / (item["modality"] or "music") / sample_id
        outcome = outcomes.get(sample_id, {})
        statuses[outcome.get("status") or _json(task_dir / "report.json").get("status") or "pending"] += 1
        row, seconds, task_record = _row(root, sample_id, task_dir, outcome, item, timing.get(sample_id),
                                        judge_sample, judge_rubrics.get(sample_id, []), offline=offline)
        rows.append(row)
        task_records.append(task_record)
        if seconds is not None:
            durations.append(seconds)
    completed, pending = statuses["completed"], statuses["pending"]
    summary = (f"样本数：{len(rows)}；完成：{completed}；失败：{len(rows) - completed - pending}；待运行：{pending}；"
               f"有计时样本：{len(durations)}；平均 Agent 执行时长：")
    summary += f"{sum(durations) / len(durations):.2f} 秒" if durations else "未记录"
    if result.get("paused"):
        summary += "；批次已暂停"
    notice = _details("暂停原因", result["pause_reason"]) if result.get("pause_reason") else ""
    evaluated = sum(str(sample_id) in judge_samples for sample_id in selected_ids)
    summary += f"；已有评估：{evaluated}/{len(rows)}"
    toolbar = '<div class="toolbar">'
    toolbar += '<label for="status-filter">状态</label><select id="status-filter">'
    toolbar += '<option value="">全部状态</option>'
    toolbar += "".join(f'<option value="{escape(value, quote=True)}">{escape(value)} ({count})</option>'
                       for value, count in sorted(statuses.items()))
    toolbar += ('</select><input id="search" type="search" placeholder="搜索 ID、指令、工具" aria-label="搜索样本">'
                '<button id="reset-filters" type="button">重置筛选</button><span id="shown" role="status" aria-live="polite"></span></div>')
    method = ('<p class="method">任务类型按原始指令与数据集操作标签自动判断，与运行成败、评分无关。'
              'Qwen Judge 分数读取 metrics/per_sample.json；展开可查看 results.jsonl 中的逐项投票与理由。'
              'IFR 为指令遵循通过比例，CR 为一致性通过比例，EMR 为全部项目通过（0/1）。未评分显示“未评估”。'
              'overview 追踪实际交付采用的模型产物与播放处理，并逐项对照 IFR/CR 要求和 Judge 判断，不额外调用模型。'
              '<a href="metrics/task_metrics.json">按任务类型汇总分数（JSON）</a>按样本取算术平均，未评估样本不参与平均。</p>')
    title = escape(root.name)
    headings = ("id", "source audio", "output audio", "qwen-judge evaluation", "overview",
                "process", "process output audio", "tool-use")
    html = (
        '<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<meta name="batch-report-samples" content="{len(rows)}">\n'
        f'<title>{title} 报告</title>\n<style>{STYLE}</style>\n<script>{FILTER_SCRIPT}</script>\n</head>\n<body>\n<main>\n'
        f'<h1>{title}</h1>\n<p class="summary">{escape(summary)}</p>{notice}\n{method}\n{toolbar}\n'
        '<div id="report-integrity" class="report-warning" role="status" hidden></div>\n'
        '<div class="table-wrap"><table id="batch-samples">\n<thead><tr>'
        + "".join(f"<th>{heading}</th>" for heading in headings)
        + '</tr></thead>\n<tbody>' + "\n".join(rows) + '</tbody></table></div>\n'
        + '<div id="report-complete" hidden></div>\n</main>\n</body>\n</html>\n'
    )
    task_snapshot = root / ".report-tasks.json.tmp"
    task_snapshot.write_text(json.dumps({**saved_tasks, "classification": "instruction-rules-v1", "tasks": task_records},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
    task_snapshot.replace(root / "report-tasks.json")
    metrics_dir = root / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    metrics_snapshot = metrics_dir / ".task_metrics.json.tmp"
    metrics_snapshot.write_text(json.dumps(build_task_metrics(task_records, judge_samples),
                                           ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    metrics_snapshot.replace(metrics_dir / "task_metrics.json")
    destination = root / "report.html"
    _write_html_report(destination, html, len(rows))
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Existing batch output directory.")
    parser.add_argument("--offline", action="store_true", help="Use cached translations without API calls.")
    args = parser.parse_args()
    print(generate_batch_report(args.output_dir, offline=args.offline))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
