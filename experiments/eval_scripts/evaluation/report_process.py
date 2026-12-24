"""Render the controller's persisted decisions and tool exchanges, without model calls."""
from __future__ import annotations

from html import escape
import json
import os
from pathlib import Path
from typing import Any


def _records(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _session_events(task_dir: Path, logs: list[dict], turn_id: str | None) -> tuple[list[dict], str]:
    # Linux run-directory names can exceed MAX_PATH when copied to Windows.
    directory = task_dir.resolve()
    if os.name == "nt" and not str(directory).startswith("\\\\?\\"):
        directory = Path("\\\\?\\" + str(directory))
    main = [event for event in logs if event.get("role", "main") == "main"]
    session_ids = {event["session_id"] for event in main if event.get("session_id")}
    candidates = []
    for path in sorted(directory.glob(".dsh/sessions/*/*/session.v4.jsonl")):
        records = _records(path)
        header = next((record for record in records if record.get("type") == "session"), {})
        session_id = header.get("id", path.parent.name)
        if session_ids:
            if session_id not in session_ids:
                continue
            # The compact log is scoped to this run; seq keeps other turns out.
            seqs = {event["seq"] for event in main
                    if event.get("session_id") == session_id and "seq" in event}
            records = [record for record in records if record.get("seq") in seqs]
        else:
            if header.get("delegationDepth", 0) != 0:
                continue
            # Without the compact log, require a task turn ID in a user message.
            starts = [index for index, record in enumerate(records) if record.get("type") == "turn/start"]
            segments = [records[start:end] for start, end in
                        zip(starts, starts[1:] + [len(records)])]
            matches = [segment for segment in segments if turn_id and any(
                record.get("type") == "user/message"
                and turn_id in json.dumps(record.get("data", {}).get("message", {}))
                for record in segment)]
            if len(matches) != 1:
                continue
            records = matches[0]
        if records:
            candidates.append((records, "/".join(path.parts[-5:])))
    # Never choose an arbitrary archived session if the evidence is ambiguous.
    if len(candidates) == 1:
        return candidates[0]
    return [], ""


def _format(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def _details(label: str, value: Any) -> str:
    return f"<details><summary>{escape(label)}</summary><pre>{escape(_format(value))}</pre></details>"


def _excerpt(label: str, value: str, limit: int = 650) -> str:
    excerpt = value if len(value) <= limit else value[:limit] + "…"
    html = f'<div class="trace-label">{escape(label)}</div><div class="trace-excerpt">{escape(excerpt)}</div>'
    if len(value) > limit:
        html += _details(f"展开完整原文（{len(value)} 字符）", value)
    return html


def _text(blocks: list[dict], kind: str) -> str:
    return "\n\n".join(block.get("text", "") for block in blocks
                       if block.get("type") == kind and block.get("text"))


def _arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _decision_rounds(task_dir: Path, logs: list[dict], turn_id: str | None):
    records, source = _session_events(task_dir, logs, turn_id)
    complete = bool(records)
    if not records:
        # Older projects only saved the assistant's public text, without reasoning.
        records = [{**event, "data": {"message": {"content": [
            {"type": "text", "text": event.get("text", "")}]}}}
            if event.get("type") == "assistant/message" else
            {**event, "data": {"name": event.get("name"), "callId": event.get("call_id")}}
            for event in logs if event.get("role", "main") == "main"]
        source = "logs/dsh-events.jsonl（简化日志）"
    rounds: list[dict] = []
    calls: dict[str, dict] = {}
    for event in records:
        kind, data = event.get("type"), event.get("data", {})
        if kind == "assistant/message":
            rounds.append({"seq": event.get("seq"), "data": data, "calls": []})
        elif kind == "tool/call":
            if not rounds:
                rounds.append({"seq": None, "data": {}, "calls": []})
            call = {**data, "seq": event.get("seq"), "results": []}
            rounds[-1]["calls"].append(call)
            if data.get("callId"):
                calls[data["callId"]] = call
        elif kind == "tool/result":
            message = data.get("message", {})
            call_id = message.get("toolCallId") or message.get("source", {}).get("callId")
            if call_id in calls:
                calls[call_id]["results"].append({"seq": event.get("seq"), **message})
    return rounds, source, complete


def render_process_trace(task_dir: Path, logs: list[dict], turn_id: str | None) -> str:
    rounds, source, complete = _decision_rounds(task_dir, logs, turn_id)
    if not rounds:
        return '<div class="missing">DeepSeek 思考与回复日志缺失，无法还原决策依据。</div>'
    html = '<div class="process-trace"><p class="trace-note">按实际事件顺序还原；思考、回复和工具返回均摘自日志原文。route 为本轮实际调用；原因见本轮思考，未记录的原因不作补写。</p>'
    html += f'<div class="path">来源：{escape(source)}</div>'
    if not complete:
        html += '<div class="missing">完整 session 日志缺失；简化日志未保存的思考、请求和返回无法还原。</div>'
    for index, round_ in enumerate(rounds, 1):
        data = round_["data"]
        message = data.get("message", {})
        blocks = message.get("content", [])
        reasoning, response = _text(blocks, "reasoning"), _text(blocks, "text")
        model = message.get("source", {}).get("model", "DeepSeek（模型名未记录）")
        names = [call.get("name") or "unknown" for call in round_["calls"]]
        route = " → ".join(names) if names else "最终回复（本轮无工具调用）"
        route_label = " / ".join(
            name + (f" ×{names.count(name)}" if names.count(name) > 1 else "")
            for name in dict.fromkeys(names)
        ) if names else "最终回复"
        html += (f'<details class="decision-round"><summary><strong>第 {index} 轮 · {escape(model)}</strong>'
                 f'<span class="round-route">route → {escape(route_label)}</span></summary>')
        html += f'<div class="path">assistant seq={escape(str(round_["seq"]))} · step={escape(str(data.get("step", "未记录")))}</div>'
        if index == 1:
            received = "接收上方 instruction 与运行上下文。"
        else:
            previous = rounds[index - 2]["calls"]
            received = "接收上一轮工具结果：" + "；".join(
                f'{call.get("name", "unknown")}（call_id={call.get("callId") or "未记录"}；'
                + ("result seq=" + ",".join(str(result["seq"]) for result in call["results"])
                   if call["results"] else "返回未记录") + "）" for call in previous)
            if not previous:
                received = "承接上一轮 assistant 回复；期间没有已记录的工具调用。"
        html += f'<div class="trace-input">{escape(received)}</div>'
        if reasoning:
            html += _excerpt("思考过程 / route 依据（原文摘录）", reasoning, 1000)
        else:
            html += '<div class="missing">本轮未记录非空思考文本；决策仅以回复及实际调用为据。</div>'
        if response:
            html += _excerpt("思考结果 / assistant 回复（原文摘录）", response, 850)
        html += f'<div class="trace-route"><strong>本轮决策 / route → {escape(route)}</strong></div>'
        for position, call in enumerate(round_["calls"], 1):
            html += f'<div class="trace-tool"><strong>{index}.{position} 调用 {escape(call.get("name") or "unknown")}</strong>'
            html += f'<div class="path">call_id={escape(str(call.get("callId") or "未记录"))} · call seq={escape(str(call.get("seq")))}</div>'
            if "arguments" in call:
                arguments = _arguments(call["arguments"])
                html += _excerpt("给工具的请求（摘录）", _format(arguments), 550)
                html += _details("给工具的请求 / arguments（完整）", arguments)
            else:
                html += '<div class="missing">给工具的请求参数未记录。</div>'
            for result in call["results"]:
                error = result.get("isError")
                status = "错误" if error is True else "成功" if error is False else "状态未记录"
                html += f'<div class="trace-label">工具输出 · {status} · result seq={escape(str(result["seq"]))}</div>'
                output = _text(result.get("content", []), "text")
                if output:
                    html += _excerpt("返回内容（原文摘录）", output, 550)
                html += _details("工具输出结果（完整）", {key: value for key, value in result.items() if key != "seq"})
            if not call["results"]:
                html += '<div class="missing">工具输出结果未记录；无法确认本次调用是否成功。</div>'
            html += "</div>"
        if index < len(rounds):
            html += f'<div class="trace-next">↓ 上述返回与已有上下文进入第 {index + 1} 轮；对结果的判断和下一步原因见该轮思考。</div>'
        else:
            html += '<div class="trace-next">本次已保存的 Controller 轨迹结束。</div>'
        html += "</details>"
    return html + "</div>"
