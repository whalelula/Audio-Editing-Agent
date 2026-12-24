"""Connect persisted Agent decisions and adopted audio lineage to Judge evidence."""
from __future__ import annotations

from collections import Counter
from html import escape
import json
import re

from evaluation.report_scores import _check_focus, _excerpt, _judge_excerpt


def adopted_sources(project: dict, context: dict, report: dict, operations: list[dict]) -> dict:
    """Trace audible render sources; never assume the last candidate was adopted."""
    result = {"basis": "", "clips": [], "operation_indices": []}
    if not report.get("output_path"):
        result["basis"] = "没有本轮交付音频；候选或回滚后的播放状态不作为最终采用证据。"
        return result
    render_id = report.get("render_id")
    render = next((item for item in context.get("renders", [])
                   if render_id and item.get("render_id") == render_id), None)
    if render is not None and isinstance(render.get("playlist"), dict):
        playlist = render["playlist"]
        result["basis"] = f"交付 render {render_id} 的播放快照"
    else:
        playlist = project.get("playlist", {})
        result["basis"] = "当前 project 播放列表（交付 render 快照缺失，来源未获快照确认）"
    origins = {}
    for index, operation in enumerate(operations, 1):
        for label, asset_id in operation.get("outputs", {}).items():
            if isinstance(asset_id, str):
                origins[asset_id] = (index, operation, label)
    used = set()

    def trace(asset_id: str, visited: set[str]) -> list[dict]:
        if asset_id in visited:
            return [{"asset_id": asset_id, "origin": "来源记录存在循环，停止追踪"}]
        if asset_id in origins:
            index, operation, label = origins[asset_id]
            used.add(index)
            parent = operation.get("input_sample_id")
            chain = trace(parent, visited | {asset_id}) if parent else []
            return chain + [{"asset_id": asset_id, "origin": "operation", "index": index,
                             "tool": operation.get("tool", "unknown"), "operation": operation.get("operation"),
                             "output_label": label, "parameters": operation.get("parameters", {}),
                             "reference_sample_id": operation.get("reference_sample_id"),
                             "input_sample_id": parent}]
        origin = ("原始输入" if asset_id == project.get("original_sample_id") else
                  "参考输入" if asset_id == project.get("reference_sample_id") else "导入资产，缺少生成/处理来源记录")
        return [{"asset_id": asset_id, "origin": origin}]

    clips = playlist.get("clips", {})
    for clip_id, clip in (clips.items() if isinstance(clips, dict) else enumerate(clips)):
        if not clip.get("source_id") or clip.get("gain", 1) == 0 or clip.get("muted"):
            continue
        end = clip.get("source_end")
        if isinstance(end, (int, float)) and end <= clip.get("source_offset", 0):
            continue
        result["clips"].append({"clip_id": str(clip_id), **clip,
                                "lineage": trace(clip["source_id"], set())})
    result["operation_indices"] = sorted(used)
    return result


def _paragraph(label: str, content: str) -> str:
    return f"<p><strong>{escape(label)}：</strong>{escape(content)}</p>"


def _operation_label(node: dict) -> str:
    params = node.get("parameters", {})
    settings = [f"{key}={params[key]}" for key in ("mode", "track_name", "instrument", "description", "strength")
                if key in params]
    mode = node.get("operation") or ""
    return str(node.get("tool", "unknown")) + f" / {mode}" + (f"（{', '.join(settings)}）" if settings else "")


def _process(operations: list[dict], steps: list[dict], calls: list[dict], report: dict) -> str:
    names = Counter(item.get("name", "") for item in (calls or steps))
    stages = []
    observations = sum(count for name, count in names.items() if name.startswith("omni") and name != "omni_review")
    if observations:
        stages.append(f"观察/分析 {observations} 次")
    if operations:
        groups = Counter(_operation_label(op) for op in operations)
        stages.append("候选处理：" + "；".join(f"{tool} ×{count}" for tool, count in groups.items()))
    if names["omni_review"]:
        stages.append(f'独立 review {names["omni_review"]} 次')
    arrangement = sum(count for name, count in names.items() if name.startswith("playing_") and name != "playing_inspect")
    if arrangement:
        stages.append(f"播放编排/替换 {arrangement} 次")
    if names["mixing_render"]:
        stages.append(f'混合渲染 {names["mixing_render"]} 次')
    stages.append("已导出交付" if report.get("output_path") else "未提供本轮交付")
    html = _paragraph("Agent 流程", " → ".join(stages))
    if not operations and not calls and not steps:
        html += _paragraph("记录限制", "执行步骤记录缺失，无法还原具体处理路线。")
    errors = [str(step["error"]) for step in steps if step.get("status") == "failed" and step.get("error")]
    error = report.get("reason") or report.get("error") or (errors[-1] if errors else None)
    if error:
        html += _paragraph("执行异常记录", _excerpt(error, 220))
    # Preserve the Agent's stated selection/rejection reason separately from durable provenance.
    decisions = [line.strip() for line in str(report.get("summary", "")).splitlines()
                 if re.search(r"\b(selection|selected|adopted|chose|chosen|rejected|discarded)\b|采用|弃用|选择", line, re.I)]
    if decisions:
        html += _paragraph("Agent 选择说明", _excerpt(" ".join(decisions[:2]), 450))
    return html


def _adoption(provenance: dict, operations: list[dict], report: dict) -> str:
    html = _paragraph("最终采用依据", provenance["basis"])
    if not report.get("output_path"):
        return html
    if not provenance["clips"]:
        return html + _paragraph("最终采用", "未找到可追踪的非静音声部，无法确定模型来源。")
    items = []
    for clip in provenance["clips"]:
        chain = []
        for node in clip["lineage"]:
            if node["origin"] == "operation":
                label = f'操作 #{node["index"]} {_operation_label(node)} / {node["output_label"]} → {node["asset_id"]}'
                if not node.get("input_sample_id"):
                    label += "（未记录源音频输入）"
                if node.get("reference_sample_id"):
                    label += f'；参考条件 {node["reference_sample_id"]}'
                if node.get("operation") == "dsp":
                    label += "；DSP " + json.dumps(node.get("parameters", {}), ensure_ascii=False)
            else:
                label = f'{node["origin"]} {node["asset_id"]}'
            chain.append(label)
        settings = {key: clip.get(key, default) for key, default in (
            ("position", 0), ("source_offset", 0), ("source_end", None),
            ("gain", 1), ("playback_rate", 1), ("pitch_semitones", 0))}
        content = f'<strong>{escape(clip["source_id"])}</strong><div>{escape(" → ".join(chain))}</div>'
        content += '<div class="overview-playback">播放：' + escape(json.dumps(settings, ensure_ascii=False)) + '</div>'
        items.append(f"<li>{content}</li>")
    html += '<ul class="overview-adopted">' + "".join(items) + '</ul>'
    unused = [f'#{index} {_operation_label(op)}' for index, op in enumerate(operations, 1)
              if index not in provenance["operation_indices"]]
    if unused:
        html += _paragraph("未进入最终音频来源链", "；".join(unused)
                           + "。这些候选不能当成最终采用结果；作为参考条件的使用不等于直接混入音频。")
    return html


def _criterion(row: dict) -> str:
    question = str(row.get("question", ""))
    expected = str(row.get("right_choice", ""))
    votes = row.get("scores", [])
    rid = str(row.get("rubric_id", "?"))
    html = f'<li data-rubric-id="{escape(rid)}"><strong>{escape(rid)} · {escape(_check_focus(row))}</strong>'
    html += _paragraph("要求/比较范围", question or "未保存题目，无法定位具体要求。")
    if expected:
        html += _paragraph("应达到", expected)
    if not votes:
        html += _paragraph("评估状态", "未获得有效投票；该项按协议计零，不能据此认定编辑失败。")
    elif sum(votes) > len(votes) / 2:
        html += _paragraph("评估状态", "已有有效票多数正确，但该项仍计零；需检查完整票数及评估协议，不能直接归因于声音失败。")
    else:
        attempts = [attempt for attempt in row.get("attempts_detail", []) if attempt.get("score") == 0 and attempt.get("reason")]
        if attempts:
            # Keep a concrete observation/conclusion, including timeline references.
            html += _paragraph("Judge 判断", _judge_excerpt(str(attempts[0]["reason"]), False, limit=450))
        else:
            html += _paragraph("Judge 判断", "该项未过，但未保存理由，不能进一步诊断听觉问题。")
    if votes:
        html += _paragraph("有效票", f"{votes}；{sum(value == 1 for value in votes)} 票通过，{sum(value == 0 for value in votes)} 票未过"
                           + ("（存在分歧）" if 0 in votes and 1 in votes else ""))
    if row.get("errors"):
        html += '<details><summary>评估错误记录</summary><pre>' + escape(json.dumps(row["errors"], ensure_ascii=False, indent=2)) + '</pre></details>'
    return html + '</li>'


def _evaluation(category: str, sample: dict | None, rubrics: list[dict]) -> str:
    label = "Instruction following（IFR）" if category == "Instruction Following" else "Consistency（CR）"
    rows = [row for row in rubrics if row.get("category") == category]
    html = f'<section class="overview-evaluation"><strong>{label}</strong>'
    if sample is None:
        return html + '<p>未评估，暂不能判断具体达标情况。</p></section>'
    if sample.get("has_prediction") is False:
        return html + '<p>评估时无交付音频，按协议计零；不据此推断具体听觉缺陷。</p></section>'
    if not rows:
        return html + '<p>逐项记录缺失，不能仅凭汇总分数定位具体问题。</p></section>'
    failed = [row for row in rows if row.get("score") == 0]
    if not failed:
        if all(row.get("score") == 1 for row in rows):
            html += f'<p>全部 {len(rows)} 项检查均通过；没有记录到该类未过项。</p>'
        else:
            html += '<p>存在未计分项目，当前证据不完整。</p>'
        return html + '</section>'
    html += f'<p>{len(failed)}/{len(rows)} 项未过；以下按具体要求与 Judge 结果对照。</p>'
    html += '<ol class="overview-criteria">' + "".join(_criterion(row) for row in failed[:2]) + '</ol>'
    if len(failed) > 2:
        html += f'<details><summary>其余 {len(failed) - 2} 项具体问题</summary><ol class="overview-criteria">'
        html += "".join(_criterion(row) for row in failed[2:]) + '</ol></details>'
    return html + '</section>'


def _comparison(provenance: dict, project: dict, sample: dict | None, rubrics: list[dict]) -> str:
    if not sample or sample.get("has_prediction") is False or not provenance["clips"]:
        return ""
    nodes = [node for clip in provenance["clips"] for node in clip["lineage"] if node["origin"] == "operation"]
    models = list(dict.fromkeys(_operation_label(node) for node in nodes if node.get("operation") != "dsp"))
    audible_failures = [row for row in rubrics if row.get("score") == 0 and row.get("scores")
                        and sum(row["scores"]) <= len(row["scores"]) / 2]
    if_failures = [row for row in audible_failures if row.get("category") == "Instruction Following"]
    cr_failures = [row for row in audible_failures if row.get("category") == "Consistency"]
    observations = []
    if models:
        observations.append("最终交付采用 " + "、".join(models) + " 的产物。")
    if cr_failures and models:
        direct_original = any(clip["source_id"] == project.get("original_sample_id") for clip in provenance["clips"])
        generated = any(not node.get("input_sample_id") and node.get("operation") == "generate" for node in nodes)
        if direct_original:
            observations.append("原始声部与处理产物共同进入播放；Judge 的 CR 未过项说明这种编排仍未满足相应保留要求。")
        elif generated:
            observations.append("所采用的生成支路未记录源音频输入，且原始输入没有直接进入最终播放；内容保留依赖生成重建，需要逐项核对原旋律、节奏和声音事件。")
        else:
            observations.append("最终播放采用模型衍生产物；模型成功返回和 Agent 采用候选本身没有保证这些内容保留要求。")
    if if_failures:
        observations.append("Judge 仍未认可编辑目标的检查：" + "、".join(str(row.get("rubric_id")) for row in if_failures) + "；具体要求与未达标现象见 IFR 对照。")
    if cr_failures:
        observations.append("Judge 指出的保留损失涉及 " + "、".join(dict.fromkeys(_check_focus(row) for row in cr_failures))
                            + "，对应 " + "、".join(str(row.get("rubric_id")) for row in cr_failures) + "；具体窗口和判断见 CR 对照。")
    if not audible_failures and sample.get("EMR") == 1:
        observations.append("该交付在已有 Judge 中同时满足编辑目标与保留要求；下面分别列出两类验收结果。")
    return _paragraph("流程与评估对照", "".join(observations)) if observations else ""


def render_overview(sample: dict | None, rubrics: list[dict], *, operations: list[dict],
                    steps: list[dict], report: dict, status: str, project: dict | None = None,
                    context: dict | None = None, calls: list[dict] | None = None,
                    provenance_operations: list[dict] | None = None) -> str:
    all_operations = operations if provenance_operations is None else provenance_operations
    provenance = adopted_sources(project or {}, context or {}, report, all_operations)
    html = '<div class="overview">'
    html += _process(operations, steps, calls or [], report)
    html += _adoption(provenance, all_operations, report)
    html += _comparison(provenance, project or {}, sample, rubrics)
    if sample is None:
        html += _paragraph("评估结论", "未评估，暂无 EMR 结论。")
    else:
        emr = sample.get("EMR")
        html += _paragraph("评估结论", f"EMR={emr}；以下结论来自已保存的 Judge，工具执行成功或 Agent 自评通过不代替最终评估。")
        if status == "pending":
            html += _paragraph("记录范围", "分数来自历史评估；当前任务仍待运行，无法从当前工程确认当时采用的模型。")
    html += _evaluation("Instruction Following", sample, rubrics)
    html += _evaluation("Consistency", sample, rubrics)
    return html + '</div>'
