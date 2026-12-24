"""Evidence-backed Chinese summaries for Agent listening, decisions, and delivery."""
from __future__ import annotations

from html import escape
import json
import math

from evaluation.report_locale import ChineseReportText
from evaluation.report_process import _arguments, _decision_rounds, _details, _text

REVIEW_TOOLS = {"omni_listen", "omni_review"}
FINAL_TOOLS = {"playing_update", "playing_add", "playing_remove", "playing_replace",
               "mixing_render", "workflow_verify", "workflow_finish"}
PLAN_KEYS = (
    "mode", "operation", "style", "prompt", "target_prompt", "description", "instruction",
    "target", "target_class", "track_name", "instrument", "instrument_group", "preset_id",
    "lead_voice", "midi_id", "effects", "pitch_semitones", "playback_rate", "gain", "properties",
)
PARAMETER_LABELS = {
    "mode": "模式", "operation": "操作", "style": "目标风格", "prompt": "生成描述",
    "target_prompt": "目标描述", "description": "描述", "instruction": "处理指令",
    "target": "目标声部", "target_class": "目标类别", "track_name": "轨道", "instrument": "乐器",
    "instrument_group": "乐器组", "preset_id": "音色预设", "lead_voice": "主旋律声部",
    "midi_id": "MIDI", "effects": "效果链", "pitch_semitones": "移调半音数",
    "playback_rate": "播放速率", "gain": "增益", "properties": "播放参数",
}
STATUS = {"pass": "通过", "fail": "未通过", "partial": "评分不完整", "assessed": "已评分",
          "uncertain": "尚不确定", "completed": "已完成", "incomplete": "未完成",
          "failed": "失败", "agent_error": "Agent 出错", "cancelled": "已取消", "pending": "待运行"}


def _payloads(call):
    for result in call["results"]:
        value = _arguments(_text(result.get("content", []), "text"))
        yield value, result.get("isError") is True


def _params(call):
    value = _arguments(call.get("arguments", {}))
    return value if isinstance(value, dict) else {}


def _reasoning(round_):
    message = round_["data"].get("message", {})
    return _text(message.get("content", []), "reasoning") or _text(message.get("content", []), "text")


def _identifier(row):
    if isinstance(row, dict):
        return row.get("sample_id") or row.get("render_id") or ""
    return row if isinstance(row, str) else ""


def _note(label, body):
    if not body:
        return ""
    if len(body) > 300:
        return _details(label, body)
    return f'<p><strong>{escape(label)}</strong> {escape(body)}</p>'


def _review(call, text):
    params = _params(call)
    identity = _identifier(params)
    bounds = ""
    if params.get("start_seconds") is not None or params.get("end_seconds") is not None:
        bounds = f' · {params.get("start_seconds", 0)}–{params.get("end_seconds", "结尾")} 秒'
    name = call.get("name", "")
    html = f'<li><strong>{escape(name)}</strong> <code>{escape(identity)}</code>{escape(bounds)}'
    question = params.get("question") or params.get("criteria")
    html += _note("问题", text(question) if question else "未记录问题。")
    found = False
    for value, failed in _payloads(call):
        found = True
        if isinstance(value, dict):
            status = value.get("status", "")
            html += _note("评审状态", STATUS.get(status, status))
            if name == "omni_listen":
                answer = value.get("answer")
                windows = value.get("windows") or []
                if answer:
                    html += _note("听音结论", text(answer))
                extra = [f'{row.get("start", 0)}–{row.get("end", "?")} 秒\n{text(row.get("text"))}'
                         for row in windows if row.get("text") and row["text"] != answer]
                if extra:
                    html += _details("分段听音", "\n\n".join(extra))
                if not answer and not extra:
                    html += _note("听音结论", text(value.get("error")) or "未记录听音结论。")
            else:
                evidence = value.get("evidence") or value.get("answer") or value.get("summary")
                items = evidence if isinstance(evidence, list) else [evidence]
                html += _note("评审结论", "\n".join(text(item) for item in items if item)
                              or text(value.get("reason")) or "未记录评审依据。")
                html += _note("建议修正", text(value.get("suggested_correction")))
        else:
            html += _note("调用失败" if failed else "听音结论", text(value) or "未记录返回。")
    if not found:
        html += _note("听音结论", "未记录返回。")
    return html + "</li>"


def _plan(calls, text):
    html = '<ul class="summary-list">'
    for call in calls:
        name = call.get("name", "")
        params = _params(call)
        if name == "todo_write":
            for row in params.get("todos", []):
                html += "<li>" + escape(text(row.get("content"))) + "</li>"
            continue
        details = []
        for key in PLAN_KEYS:
            value = params.get(key)
            if value is not None and value != "":
                if not isinstance(value, str):
                    value = json.dumps(value, ensure_ascii=False)
                elif key in {"style", "prompt", "target_prompt", "description", "instruction"}:
                    value = text(value)
                details.append(f'{PARAMETER_LABELS[key]}　{value}')
        html += f'<li><strong>{escape(name)}</strong>'
        if details:
            html += _note("方案参数", "\n".join(details))
        payloads = list(_payloads(call))
        if any(failed for _, failed in payloads):
            html += _note("执行异常", "该方案有失败的调用，详见原始执行记录。")
        html += "</li>"
    return html + "</ul>"


def _stage_events(rounds, creative_tools):
    stages = []
    made_candidate = False
    known_todos = set()
    initial_todos = []
    def add(kind, call, index):
        if not stages or stages[-1]["kind"] != kind:
            stages.append({"kind": kind, "entries": []})
        stages[-1]["entries"].append((index, call))

    comparison_index = _last_comparison(rounds)
    for index, round_ in enumerate(rounds):
        for call in round_["calls"]:
            name = call.get("name", "")
            params = _params(call)
            if name in REVIEW_TOOLS:
                add("评审" if made_candidate or name == "omni_review" else "听音", call, index)
            elif name == "todo_write":
                new = [row for row in params.get("todos", []) if row.get("content") and
                       row.get("status") != "completed" and row["content"] not in known_todos]
                known_todos.update(row["content"] for row in new)
                if new:
                    plan = {**call, "arguments": {"todos": new}}
                    if made_candidate:
                        add("规划", plan, index)
                    else:
                        initial_todos.append((index, plan))
            elif (name in creative_tools and (name not in FINAL_TOOLS or index < comparison_index)
                  and params.get("mode") != "list_presets"):
                for plan_index, plan in initial_todos:
                    add("规划", plan, plan_index)
                initial_todos.clear()
                add("规划", call, index)
                made_candidate = True
            elif name == "mixing_render" and not made_candidate:
                for plan_index, plan in initial_todos:
                    add("规划", plan, plan_index)
                initial_todos.clear()
                add("规划", call, index)
                made_candidate = True
    for plan_index, plan in initial_todos:
        add("规划", plan, plan_index)
    return stages


def _last_comparison(rounds):
    return max((index for index, round_ in enumerate(rounds)
                if any(call.get("name") == "omni_compare" for call in round_["calls"])), default=-1)


def _comparison(context, report, text, audio):
    records = context.get("comparisons") or report.get("assessments") or []
    records = [row for row in records if isinstance(row, dict) and row.get("candidates")]
    if not records:
        return '<p class="missing">没有已记录的候选比较。</p>'
    html = ""
    for index, row in enumerate(records, 1):
        label = f'第 {index} 次比较 · {STATUS.get(row.get("status"), "评分状态未记录")}'
        html += f'<details {"open" if index == len(records) else ""}><summary>{escape(label)} · <code>{escape(row.get("comparison_id") or "")}</code></summary>'
        score = row.get("score_summary") or {}
        weights = score.get("weights") or {}
        if weights:
            html += _note("评分权重", " · ".join(f"{label} {weights[key]}"
                          for key, label in DIMENSIONS if key in weights))
        scores = {_identifier(item.get("candidate")): item for item in score.get("candidates", [])}
        for position, candidate in enumerate(row["candidates"], 1):
            ident = _identifier(candidate)
            if not ident:
                continue
            html += audio(ident, row.get("candidate_regions", {}).get(ident), f"候选 {position} · {ident}")
            item = scores.get(ident, {})
            values = []
            for key, label in DIMENSIONS:
                value = item.get(key)
                formatted = f"{value:.2f}" if isinstance(value, (int, float)) and math.isfinite(value) else "未得分"
                values.append(f"{label} {formatted}")
            html += _note("得分", " · ".join(values))
            evidence = []
            for key in ("instruction_quality", "consistency"):
                for pair in row.get(key, []):
                    for assessment in pair.get("assessments", []):
                        if _identifier(assessment.get("identity")) == ident:
                            notes = assessment.get("evidence") or []
                            evidence.extend(notes if isinstance(notes, list) else [notes])
            if evidence:
                html += _note("评分依据", "\n".join(text(line) for line in dict.fromkeys(
                    str(value) for value in evidence if value)))
            else:
                html += _note("评分依据", "未记录该候选的评分依据。")
        html += "</details>"
    return html


DIMENSIONS = (("instruction_score", "指令符合度"), ("consistency_score", "保留一致性"),
              ("audio_quality_score", "音频质量"), ("weighted_score", "加权总分"))


def _finish(rounds, report, text):
    selection = report.get("agent_selection") or {}
    winner = _identifier(selection.get("candidate"))
    html = _note("胜者", winner or ("已交付，未记录比较胜者。" if report.get("output_path") else "未记录胜者。"))
    html += _note("采用依据", text(selection.get("basis"), "summarize"))
    html += _note("交付渲染", report.get("render_id"))
    if report.get("output_path"):
        html += _note("交付文件", report["output_path"].replace("\\", "/").rsplit("/", 1)[-1])
    if "quality_verified" in report:
        html += _note("交付质量验证", "通过" if report["quality_verified"] is True else "未获通过确认")
    end_actions = []
    start = _last_comparison(rounds)
    if start < 0:
        start = next((index for index, round_ in enumerate(rounds)
                      if any(call.get("name") in {"workflow_verify", "workflow_finish"}
                             for call in round_["calls"])), 0)
    for round_ in rounds[start:]:
        for call in round_["calls"]:
            if call.get("name") not in FINAL_TOOLS:
                continue
            params = _params(call)
            statuses = list(_payloads(call))
            if not statuses:
                state = "返回未记录"
            elif any(error for _, error in statuses):
                state = "调用失败"
            else:
                state = "已执行"
            target = params.get("render_id") or params.get("sample_id") or params.get("clip_id") or ""
            end_actions.append(" · ".join(filter(None, (call["name"], str(target), state))))
    html += _note("收尾操作", "\n".join(end_actions))
    html += _note("交付限制", text(report.get("force_reason") or report.get("reason")))
    return html


def render_process_summary(task_dir, logs, turn_id, context, report, operations, audio, *, offline=False):
    rounds, _, complete = _decision_rounds(task_dir, logs, turn_id)
    creative_tools = {operation.get("tool") for operation in operations}
    creative_tools.update({"YuE2-generate-tool", "SteerMusic-edit-tool", "ACEStep-edit-tool",
                           "midi-render-tool", "dsp_apply", "dsp_apply_effects",
                           "playing_add", "playing_update", "mixing_render"})
    stages = _stage_events(rounds, creative_tools)
    if not complete:
        todos = [event.get("todos", []) for event in logs
                 if event.get("type") == "todo/write" and event.get("role", "main") == "main"]
        if todos and todos[-1]:
            entries = [(None, {"name": "todo_write", "arguments": {"todos": todos[-1]}, "results": []})]
            plan = next((stage for stage in stages if stage["kind"] == "规划"), None)
            if plan is not None:
                plan["entries"][:0] = entries
            else:
                stages.append({"kind": "规划", "entries": entries})
    localizer = ChineseReportText(task_dir, offline=offline)
    text = localizer.text

    def render():
        html = '<ol class="process-summary" aria-label="中文流程总结">'
        if not stages or stages[0]["kind"] != "听音":
            html += '<li><strong>听音</strong><p class="missing">未记录可还原的原音听音问答。</p></li>'
        for stage in stages:
            entries = stage["entries"]
            kind = stage["kind"]
            html += f'<li><strong>{kind}</strong>'
            if kind == "规划":
                html += _plan([call for _, call in entries], text)
                for index in dict.fromkeys(index for index, _ in entries if index is not None):
                    html += _note("Agent 规划依据", text(_reasoning(rounds[index]), "summarize"))
            else:
                html += '<ul class="summary-list">' + "".join(_review(call, text) for _, call in entries) + "</ul>"
                next_index = entries[-1][0] + 1
                reasoning = _reasoning(rounds[next_index]) if next_index < len(rounds) else ""
                html += _note("Agent 对听音结果的判断",
                              text(reasoning, "summarize") if reasoning else "未记录后续判断。")
            html += "</li>"
        html += '<li><strong>比较</strong>' + _comparison(context, report, text, audio) + "</li>"
        html += '<li><strong>完成</strong>' + _finish(rounds, report, text) + "</li></ol>"
        return html

    html = render()
    if localizer.pending:
        localizer.translate_pending()
        html = render()
    if localizer.unavailable:
        html = '<p class="missing">部分中文译文未生成，相关内容保留原文。</p>' + html
    return html
