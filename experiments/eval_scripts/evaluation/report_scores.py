"""Read persisted Qwen Judge scores; report rendering never invokes the Judge."""
from __future__ import annotations

from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path
import re
from typing import Any


def load_judge_results(metrics_dir: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    samples: dict[str, dict] = {}
    rubrics: dict[str, list[dict]] = defaultdict(list)
    try:
        values = json.loads((metrics_dir / "per_sample.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        values = []
    if isinstance(values, list):
        samples = {str(value["sample_id"]): value for value in values
                   if isinstance(value, dict) and "sample_id" in value}
    try:
        lines = (metrics_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        lines = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "sample_id" in value:
            rubrics[str(value["sample_id"])].append(value)
    return samples, dict(rubrics)


def _details(label: str, content: str) -> str:
    return f"<details><summary>{escape(label)}</summary>{content}</details>"


def _pre(value: Any) -> str:
    return "<pre>" + escape(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)) + "</pre>"


def _score(value: Any, percentage: bool = True) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return "—"
    return f"{value:.2%}" if percentage else f"{value:g}"


def render_judge_score(sample: dict | None, rubrics: list[dict], status: str) -> str:
    if sample is None:
        return '<div class="missing">未评估</div>'
    html = '<div class="score">'
    for metric, category in (("IFR", "Instruction Following"), ("CR", "Consistency"), ("EMR", None)):
        relevant = [row for row in rubrics if row.get("category") == category]
        fraction = f' <small>({sum(row.get("score") == 1 for row in relevant)}/{len(relevant)})</small>' if relevant else ""
        html += f'<div><span>{metric}</span><strong>{_score(sample.get(metric), metric != "EMR")}</strong>{fraction}</div>'
    html += '</div>'
    if sample.get("has_prediction") is False:
        html += '<div class="missing">无输出：按评估协议计 0</div>'
    if status == "pending":
        html += '<div class="missing">已有历史评估；当前样本仍待运行</div>'
    errors = [row for row in rubrics if row.get("errors") and row.get("errors") != ["missing_prediction"]]
    if errors:
        html += f'<div class="missing">Judge 错误记录：{len(errors)} 项（分数保留评估文件原值）</div>'
    if not rubrics:
        return html + '<div class="missing">逐项 Judge 记录缺失</div>'
    details = []
    for row in rubrics:
        category = {"Instruction Following": "IFR", "Consistency": "CR"}.get(row.get("category"), str(row.get("category", "")))
        result = "通过" if row.get("score") == 1 else "未过" if row.get("score") == 0 else "未计分"
        label = f'{row.get("rubric_id", "?")} {result} · {category} · {row.get("scores", [])}'
        content = '<p>' + escape(str(row.get("question", ""))) + '</p>'
        content += '<p><strong>目标选项：</strong>' + escape(str(row.get("right_choice", ""))) + '</p>'
        for index, attempt in enumerate(row.get("attempts_detail", []), 1):
            vote = f'第{index}次：choice {attempt.get("model_choice", "?")} / right {attempt.get("right_letter", "?")} / score {attempt.get("score")}'
            body = '<p>' + escape(str(attempt.get("reason", ""))) + '</p>'
            body += _pre(attempt.get("choices", []))
            content += _details(vote, body)
        if row.get("errors"):
            content += _details("错误记录", _pre(row["errors"]))
        details.append(_details(label, content))
    return html + _details(f"逐项 Judge 投票与理由（{len(rubrics)} 项）", "".join(details))


def _excerpt(text: Any, limit: int = 190) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def _judge_excerpt(reason: str, passed: bool, limit: int = 190) -> str:
    sentences = re.split(r"(?<=[.!?。！？])\s+", re.sub(r"\s+", " ", reason).strip())
    if not passed:
        contrasts = [sentence for sentence in sentences if re.search(
            r"\b(no|not|lack\w*|missing|different|instead|however|contrast|fail\w*|unchanged|identical)\b",
            sentence, re.IGNORECASE)]
        if contrasts:
            return _excerpt(contrasts[-1], limit)
    return _excerpt(sentences[-1], limit)


def _check_focus(row: dict) -> str:
    question = str(row.get("question", "")).casefold()
    consistency = row.get("category") == "Consistency"
    if re.search(r"quality|artifact|noise|deteriorat|音质|噪声|伪影", question):
        return "音质保真" if consistency else "音质/噪声目标"
    if re.search(r"lyric|language|word|sing.*english|歌词|语言|唱词", question):
        return "歌词/语言保真" if consistency else "歌词/语言目标"
    if re.search(r"melod|note|pitch|旋律|音高|音符", question):
        return "旋律/音高保真" if consistency else "旋律/音高目标"
    if re.search(r"tempo|rhythm|beat|speed|节奏|速度|节拍", question):
        return "节奏保真" if consistency else "节奏/速度目标"
    if re.search(r"volume|loud|响度|音量", question):
        return "响度保真" if consistency else "响度目标"
    if re.search(r"timbre|instrument|saxophone|guitar|piano|vocal|voice|声部|音色|乐器", question):
        return "声部/音色保真" if consistency else "目标声部/音色"
    return "内容保真" if consistency else "编辑目标"
