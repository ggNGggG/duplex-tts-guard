"""Lightweight deterministic Chinese TN & polyphone guard for LLM-based TTS.

Designed as an IP-clean, zero-external-dependency frontend preprocessor that:
1. Expands high-risk non-standard words (dates, time ranges, license plates,
   fractions, percentages, currency, verification codes, units) into
   unambiguous spoken Chinese before sending prompts to LLM TTS.
2. Applies lexicon-based polyphone disambiguation hints compatible with
   pronunciation-inpainting systems (e.g. CosyVoice3-style pinyin tags).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Pattern, Tuple

_DIGIT_MAP = {
    "0": "零",
    "1": "一",
    "2": "二",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
}

_UNIT_DIGITS = ["", "十", "百", "千"]
_BIG_UNITS = ["", "万", "亿"]

# Public high-frequency polyphone phrases for zero-dependency disambiguation.
DEFAULT_POLYPHONE_PHRASES: Dict[str, str] = {
    "银行": "[yin2][hang2]",
    "行长": "[hang2][zhang3]",
    "还行": "[hai2][xing2]",
    "重庆": "[chong2][qing4]",
    "重新": "[chong2][xin1]",
    "音乐": "[yin1][yue4]",
    "快乐": "[kuai4][le4]",
    "调低": "[tiao2][di1]",
    "调整": "[tiao2][zheng3]",
    "长得": "[zhang3][de2]",
    "过长": "[guo4][chang2]",
    "藏书": "[cang2][shu1]",
    "会计": "[kuai4][ji4]",
    "处理": "[chu3][li3]",
    "处长": "[chu4][zhang3]",
    "便宜": "[pian2][yi2]",
    "方便": "[fang1][bian4]",
    "着急": "[zhao2][ji2]",
}


def digits_to_spoken(digits: str) -> str:
    """Convert digit strings to digit-by-digit spoken characters (codes/plates)."""
    return "".join(_DIGIT_MAP.get(ch, ch) for ch in digits)


def int_to_chinese(num: int) -> str:
    """Convert a non-negative integer (< 1e12) into spoken Mandarin numerals."""
    if num == 0:
        return "零"
    if num < 0:
        return "负" + int_to_chinese(-num)

    parts: List[str] = []
    section_idx = 0
    need_zero_prefix = False
    while num > 0:
        section = num % 10000
        if section == 0:
            if parts and not need_zero_prefix:
                need_zero_prefix = True
        else:
            sec_str = _section_to_chinese(section)
            if need_zero_prefix:
                sec_str = sec_str + "零"
                need_zero_prefix = False
            if section < 1000 and num >= 10000:
                sec_str = "零" + sec_str
            parts.append(sec_str + _BIG_UNITS[section_idx])
        num //= 10000
        section_idx += 1

    spoken = "".join(reversed(parts)).lstrip("零")
    if spoken.startswith("一十") and (len(spoken) == 2 or spoken[2] not in ("万", "亿")):
        # Natural Mandarin omits leading '一' for 10..19 (e.g. '十二' vs '一十二').
        spoken = spoken[1:]
    return spoken


def _section_to_chinese(section: int) -> str:
    out: List[str] = []
    zero_pending = False
    for pos in range(4):
        digit = section % 10
        section //= 10
        if digit == 0:
            if out and not zero_pending:
                zero_pending = True
        else:
            if zero_pending:
                out.append("零")
                zero_pending = False
            out.append(_DIGIT_MAP[str(digit)] + _UNIT_DIGITS[pos])
    return "".join(reversed(out))


def decimal_to_spoken(raw: str) -> str:
    """Convert integer or decimal numeric string (commas allowed) to Mandarin."""
    cleaned = raw.replace(",", "")
    if "." not in cleaned:
        return int_to_chinese(int(cleaned))
    int_part, frac_part = cleaned.split(".", 1)
    return f"{int_to_chinese(int(int_part))}点{digits_to_spoken(frac_part)}"


@dataclass
class GuardResult:
    """Output bundle from TextGuard normalization."""

    raw_text: str
    normalized_text: str
    annotated_text: str
    applied_rules: List[str] = field(default_factory=list)
    matched_polyphones: Dict[str, str] = field(default_factory=dict)


class TextGuard:
    """Deterministic Chinese/Code-switch text normalizer and polyphone annotator."""

    def __init__(self, polyphone_phrases: Optional[Dict[str, str]] = None) -> None:
        self.polyphone_phrases = dict(polyphone_phrases or DEFAULT_POLYPHONE_PHRASES)
        self._rules: List[Tuple[str, Pattern[str], object]] = [
            (
                "date_ymd",
                re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日"),
                lambda m: (
                    f"{digits_to_spoken(m.group(1))}年"
                    f"{int_to_chinese(int(m.group(2)))}月"
                    f"{int_to_chinese(int(m.group(3)))}日"
                ),
            ),
            (
                "time_range",
                re.compile(r"(\d{2}):(\d{2})\s*[-~至到]\s*(\d{2}):(\d{2})"),
                lambda m: (
                    f"{_clock_to_spoken(m.group(1), m.group(2))}至"
                    f"{_clock_to_spoken(m.group(3), m.group(4))}"
                ),
            ),
            (
                "time_point",
                re.compile(r"(?<!\d)(\d{2}):(\d{2})(?!\d)(整?)"),
                lambda m: _clock_to_spoken(m.group(1), m.group(2), keep_zheng=bool(m.group(3))),
            ),
            (
                "license_plate",
                re.compile(r"([京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z])·?([A-Z0-9]{5,6})"),
                lambda m: m.group(1) + digits_to_spoken(m.group(2)),
            ),
            (
                "currency",
                re.compile(r"[¥￥]\s*([\d,]+(?:\.\d+)?)\s*元?"),
                lambda m: f"{decimal_to_spoken(m.group(1))}元",
            ),
            (
                "percent",
                re.compile(r"(\d+(?:\.\d+)?)%"),
                lambda m: f"百分之{decimal_to_spoken(m.group(1))}",
            ),
            (
                "fraction",
                re.compile(r"(?<![A-Za-z0-9.])(\d+)/(\d+)(?![A-Za-z0-9.])"),
                lambda m: f"{int_to_chinese(int(m.group(2)))}分之{int_to_chinese(int(m.group(1)))}",
            ),
            (
                "temperature",
                re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:℃|°C)"),
                lambda m: (
                    ("零下" + decimal_to_spoken(m.group(1)[1:]))
                    if m.group(1).startswith("-")
                    else decimal_to_spoken(m.group(1))
                )
                + "摄氏度",
            ),
            (
                "hotline_hyphen",
                re.compile(r"(?<!\d)(\d{3,4})-(\d{3,4})-(\d{3,4})(?!\d)"),
                lambda m: digits_to_spoken(m.group(1) + m.group(2) + m.group(3)),
            ),
            (
                "unit_speed_time",
                re.compile(r"(\d+(?:\.\d+)?)\s*(km/h|GHz|kHz|kbps|fps|ms|min|MB|GB|km|m)(?![A-Za-z])"),
                lambda m: _unit_to_spoken(m.group(1), m.group(2)),
            ),
            (
                "code_digits",
                re.compile(r"(验证码|取件码|热线|电话|尾号|车牌|G)\s*([0-9]{2,11})"),
                lambda m: m.group(1) + digits_to_spoken(m.group(2)),
            ),
            (
                "semver",
                re.compile(r"(?<![A-Za-z])v(\d+(?:\.\d+)+)(?![\d.])"),
                lambda m: "v" + "点".join(digits_to_spoken(p) for p in m.group(1).split(".")),
            ),
            (
                "generic_number",
                re.compile(r"(?<![A-Za-z.])\d+(?:\.\d+)?|\d+(?:\.\d+)?"),
                lambda m: decimal_to_spoken(m.group(0)),
            ),
        ]

    def process(self, text: str) -> GuardResult:
        """Normalize NSW patterns and optionally annotate polyphones."""
        normalized = text
        applied: List[str] = []
        for rule_name, pattern, repl in self._rules:
            updated, count = pattern.subn(repl, normalized)
            if count > 0:
                applied.append(rule_name)
                normalized = updated

        # Collapse redundant spaces around Chinese dates/times introduced in raw text.
        normalized = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", normalized)

        annotated = normalized
        matched: Dict[str, str] = {}
        for phrase in sorted(self.polyphone_phrases, key=len, reverse=True):
            if phrase in annotated:
                hint = self.polyphone_phrases[phrase]
                matched[phrase] = hint
                annotated = annotated.replace(phrase, f"{phrase}{hint}")

        return GuardResult(
            raw_text=text,
            normalized_text=normalized,
            annotated_text=annotated,
            applied_rules=applied,
            matched_polyphones=matched,
        )


def _clock_to_spoken(hour_str: str, min_str: str, keep_zheng: bool = False) -> str:
    h_spoken = digits_to_spoken(hour_str) if hour_str.startswith("0") else int_to_chinese(int(hour_str))
    m_val = int(min_str)
    if m_val == 0:
        return f"{h_spoken}点整"
    m_spoken = ("零" + int_to_chinese(m_val)) if min_str.startswith("0") else int_to_chinese(m_val)
    suffix = "整" if keep_zheng else ""
    return f"{h_spoken}点{m_spoken}分{suffix}"


def _unit_to_spoken(num_str: str, unit: str) -> str:
    unit_map = {
        "km/h": "公里每小时",
        "GHz": "吉赫兹",
        "kHz": "千赫兹",
        "kbps": "千比特每秒",
        "fps": "帧每秒",
        "ms": "毫秒",
        "min": "分钟",
        "MB": "兆字节",
        "GB": "吉字节",
        "km": "公里",
        "m": "米",
    }
    return f"{decimal_to_spoken(num_str)}{unit_map.get(unit, unit)}"
