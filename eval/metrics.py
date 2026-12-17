"""Objective TTS evaluation metrics (edit distance CER/WER, TTFA, RTF)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Sequence
import numpy as np


_PUNCT_RE = re.compile(r"[\s，。！？、；：“”‘’（）()《》【】\[\].,!?;:'\"·]+")


def strip_punctuation(text: str) -> str:
    """Remove whitespace and punctuation for fair Chinese/mixed CER scoring."""
    return _PUNCT_RE.sub("", text).lower()


def compute_edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute Levenshtein edit distance in O(len(hyp)) memory."""
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        r_tok = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_tok == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def compute_cer(ref_text: str, hyp_text: str) -> float:
    """Compute character error rate (punctuation-stripped)."""
    ref_chars = list(strip_punctuation(ref_text))
    hyp_chars = list(strip_punctuation(hyp_text))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return compute_edit_distance(ref_chars, hyp_chars) / float(len(ref_chars))


def compute_wer(ref_text: str, hyp_text: str) -> float:
    """Compute whitespace-delimited word error rate."""
    ref_words = [w for w in ref_text.strip().lower().split() if w]
    hyp_words = [w for w in hyp_text.strip().lower().split() if w]
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return compute_edit_distance(ref_words, hyp_words) / float(len(ref_words))


@dataclass
class BenchmarkSummary:
    """Aggregated latency and accuracy metrics across an evaluation run."""

    total_items: int
    frontend_avg_ms: float
    ttfa_p50_ms: float
    ttfa_p95_ms: float
    rtf_mean: float
    avg_cer: float
    extra: Dict[str, float]


def summarize_runs(
    frontend_ms_list: List[float],
    ttfa_ms_list: List[float],
    rtf_list: List[float],
    cer_list: List[float],
) -> BenchmarkSummary:
    """Compute percentile and mean summary statistics over a benchmark run."""
    fe = np.array(frontend_ms_list or [0.0], dtype=np.float64)
    ttfa = np.array(ttfa_ms_list or [0.0], dtype=np.float64)
    rtf = np.array(rtf_list or [0.0], dtype=np.float64)
    cer = np.array(cer_list or [0.0], dtype=np.float64)
    return BenchmarkSummary(
        total_items=len(frontend_ms_list),
        frontend_avg_ms=float(np.mean(fe)),
        ttfa_p50_ms=float(np.percentile(ttfa, 50)),
        ttfa_p95_ms=float(np.percentile(ttfa, 95)),
        rtf_mean=float(np.mean(rtf)),
        avg_cer=float(np.mean(cer)),
        extra={"frontend_p95_ms": float(np.percentile(fe, 95))},
    )
