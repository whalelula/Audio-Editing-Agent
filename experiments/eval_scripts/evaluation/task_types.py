"""Instruction-based task families for batch reports, independent of run quality."""
from __future__ import annotations

import json
import re
from typing import Any


def classify_task(instruction: str, operations: Any = None) -> str:
    """Use the requested edit, never Judge scores or the Agent's chosen tools."""
    text = re.sub(r"\s+", " ", instruction.casefold()).strip()
    if not text:
        return "未分类（缺少指令）"

    def has(pattern: str) -> bool:
        return re.search(pattern, text) is not None

    extraction = has(r"\b(extract|isolat\w*|remov\w*|separat\w*)\b|提取|分离|去除|移除")
    mixing = has(r"\b(mix\w*|apply|put|add|use)\b|叠加|混音|混合|添加|用作")
    multi_audio = has(r"audio\s*[1-9]|音频\s*[一二三四1234]|first audio|second audio")
    tempo = has(r"tempo|speed|faster|slower|变速|加速|减速|速度")
    if tempo and has(r"every occurrence|each occurrence|upon every|每次|每当|逐次"):
        return "事件变速"
    if has(r"\b(identify|locate|detect)\b|定位|识别") and has(r"\b(add|append)\b|添加|追加"):
        return "事件追加"
    if has(r"\b(match|align|synchroniz\w*)\b|对齐|匹配") and has(r"tempo|key|pitch|节奏|调性|节拍"):
        return "对齐"
    if has(r"transition|medley|splice|concatenat\w*|衔接|串烧|拼接|自然过渡"):
        return "衔接"
    if has(r"append|at the end|to the end|结尾|末尾|追加") and mixing:
        return "追加"
    if extraction and multi_audio and mixing and has(r"background|背景|accompaniment|伴奏"):
        return "提取混音"
    if multi_audio and has(r"replace|change|remix|similar|pattern|style|替换|改为|参考|风格|节奏型"):
        return "参考迁移"
    if multi_audio and mixing and has(r"background|背景|accompaniment|伴奏"):
        return "混音"
    if has(r"lyric|singing to (english|chinese|japanese|korean)|歌词|演唱.*(英语|中文)|翻唱.*语言"):
        return "歌词"
    if has(r"octave|semitone|pitch|八度|半音|变调|升调|降调") and has(r"lead|just|only|violin|主奏|仅|声部"):
        return "局部变调"
    if extraction and has(r"motif|occurrence|first occurrence|动机|第一次|首次|定位"):
        return "定位裁剪"
    if has(r"\b(crop|trim|cut)\b|裁剪|剪切") or extraction and has(r"first .*seconds|前.*秒|第.*秒"):
        return "确定性"
    if extraction:
        return "提取"
    if has(r"overdrive|distortion|spatial|reverb|delay|echo|chorus effect|过载|失真|空间感|混响|回声|延迟效果"):
        return "效果器"
    if has(r"all instruments|entire song|solo piano version|rearrang\w*|re-interpret|整曲|改编|所有乐器|独奏版本"):
        return "整曲改编"
    if has(r"beatbox|口技") and has(r"transform|convert|sound|转换|变成"):
        return "音色转换"
    if has(r"\b(replace|timbre)\b|change .*sound to|乐器替换|音色.*(变|换)|替换.*乐器"):
        return "乐器替换"
    if has(r"calmer|happier|sadder|swing|emotion|mood|feel|更平静|更开心|情绪|摇摆|律动"):
        return "情绪/律动"
    if has(r"style|version|风格|版本"):
        return "整曲改编"
    if has(r"volume.*(humming|voice|vocal)|(?:humming|voice|vocal).*volume|人声.*音量|哼唱.*音量"):
        return "混音"
    if tempo or has(r"decrescendo|crescendo|fade|volume|gain|音量|增益|渐弱|渐强|淡入|淡出|变调"):
        return "确定性"
    if mixing:
        return "叠加"

    if isinstance(operations, str):
        try:
            operations = json.loads(operations)
        except ValueError:
            operations = []
    for operation in operations or []:
        name = operation.get("operation", "") if isinstance(operation, dict) else str(operation)
        if name in {"extraction", "removal", "separation"}:
            return "提取"
        if name in {"mixing", "merging", "overlay"}:
            return "混音"
    return "其他"
