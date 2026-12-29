# -*- coding: utf-8 -*-
"""答案解析模块：从模型原始输出中提取选项字母并映射到 class_code。

规则（与任务要求一致）：
1. 优先提取符合当前题目候选范围（样本 option_order）的选项字母。
2. 将字母按该样本 options 映射为 class_code。
3. 无法解析 / 输出非法选项 / 输出多个互相矛盾答案 -> 解析失败（parse_status != ok）。
4. 绝不使用真实标签纠正或补全预测。

parse_status 取值：
- ok               : 唯一合法候选字母，成功映射类别
- empty_output     : 输出为空
- multiple_answers : 出现多个互相矛盾的候选字母
- invalid_answer   : 提取到字母但不在当前题目的候选范围内（或映射失败）
- parse_failure    : 非空输出但无法提取任何选项字母
"""
from __future__ import annotations

import re
import unicodedata

from data_loader import option_letter_to_class

FULLWIDTH_OFFSET = ord("Ａ") - ord("A")

# 显式答案表述，如 "答案：A" / "答案是A" / "Answer: A" / "应选 A"
EXPLICIT_RE = re.compile(
    r"(?:最终答案|正确答案|答案|选项|应选|选择|作答|answer|Answer|ANSWER)"
    r"\s*(?:为|是|应为|:|：)?\s*[\(（\[【*`]*\s*([A-Za-z])\s*[\)）\]】*`]*"
)
# 独立单字母：不被英文字母/数字/下划线包围，避免把类别代码（如 A4C、PSAX_MV）或英文单词中的字母误判为选项
STANDALONE_LETTER_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z])(?![A-Za-z0-9_])")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def _normalize_text(raw) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raw = str(raw)
    text = SPECIAL_TOKEN_RE.sub("", raw)
    text = THINK_BLOCK_RE.sub("", text)
    # 未闭合的 <think>：仅保留最后一个 </think> 之后内容；若无闭合则清空
    low = text.lower()
    if "<think>" in low:
        if "</think>" in low:
            text = text[low.rfind("</think>") + len("</think>") :]
        else:
            text = ""
    # 全角字母/数字转半角（仅转换全角 A-Z a-z 所在区段）
    out_chars = []
    for ch in text:
        code = ord(ch)
        if 0xFF21 <= code <= 0xFF3A or 0xFF41 <= code <= 0xFF5A:
            out_chars.append(chr(code - FULLWIDTH_OFFSET))
        else:
            out_chars.append(ch)
    text = "".join(out_chars)
    text = unicodedata.normalize("NFKC", text)
    return text.strip()


def _extract_letters(text: str) -> tuple[list[str], list[str]]:
    """返回 (显式答案字母列表, 独立单字母列表)，均已大写。"""
    explicit = [m.group(1).upper() for m in EXPLICIT_RE.finditer(text)]
    standalone = [m.group(1).upper() for m in STANDALONE_LETTER_RE.finditer(text)]
    return explicit, standalone


def parse_answer(raw_text, sample: dict, schema: dict) -> dict:
    """解析单条模型输出。

    返回字段：
      parse_status, predicted_answer, predicted_class, error_type, parse_detail
    """
    candidates = list(sample.get("option_order") or sorted(sample.get("options", {}).keys()))
    candidate_set = {str(c).upper() for c in candidates}
    text = _normalize_text(raw_text)

    def result(status: str, letter=None, cls=None, detail: str = ""):
        return {
            "parse_status": status,
            "predicted_answer": letter,
            "predicted_class": cls,
            "parse_detail": detail,
        }

    if text == "":
        return result("empty_output", detail="empty or think-only output")

    explicit, standalone = _extract_letters(text)

    def resolve(letters: list[str], source: str):
        distinct = sorted(set(letters))
        in_candidates = [l for l in distinct if l in candidate_set]
        if len(in_candidates) > 1:
            return result(
                "multiple_answers",
                detail=f"{source} letters={in_candidates}",
            )
        if len(in_candidates) == 1:
            # 显式来源若同时出现多个不同字母，仍视为矛盾
            if source == "explicit" and len(distinct) > 1:
                return result("multiple_answers", detail=f"explicit letters={distinct}")
            letter = in_candidates[0]
            # 显式答案之外若正文还出现其他候选字母（如“答案是A，也可能是B”），判为矛盾答案
            if source == "explicit":
                other_letters = sorted(
                    {l for l in standalone if l in candidate_set and l != letter}
                )
                if other_letters:
                    return result(
                        "multiple_answers",
                        detail=f"explicit={letter} plus conflicting letters={other_letters}",
                    )
            cls = option_letter_to_class(sample, letter, schema)
            if cls is None:
                return result("invalid_answer", letter=letter, detail="option->class mapping failed")
            return result("ok", letter=letter, cls=cls, detail=f"{source} letter={letter}")
        # 无候选范围内字母
        if distinct:
            return result(
                "invalid_answer",
                detail=f"{source} out-of-candidate letters={distinct}",
            )
        return result("parse_failure", detail=f"{source} no letter extracted")

    if explicit:
        return resolve(explicit, "explicit")
    if standalone:
        return resolve(standalone, "standalone")
    return result("parse_failure", detail="no option letter found")
