"""Category-level CER/WER evaluator and optional FunASR Paraformer scorer.

Run locally on deterministic frontend predictions or saved ASR transcript JSON:
    python3 -m eval.asr_cer_eval
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json

from eval.metrics import strip_punctuation
from frontend.text_guard import TextGuard


@dataclass
class EditBreakdown:
    substitutions: int
    deletions: int
    insertions: int
    ref_len: int

    @property
    def error_rate(self) -> float:
        if self.ref_len == 0:
            return 0.0
        return (self.substitutions + self.deletions + self.insertions) / float(self.ref_len)


def compute_sdi_breakdown(ref: Sequence[str], hyp: Sequence[str]) -> EditBreakdown:
    """Backtrack exact Substitution / Deletion / Insertion counts via DP."""
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    op = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
        op[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = j
        op[0][j] = "I"

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sub_cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            c_sub = dp[i - 1][j - 1] + sub_cost
            c_del = dp[i - 1][j] + 1
            c_ins = dp[i][j - 1] + 1
            best = min(c_sub, c_del, c_ins)
            dp[i][j] = best
            if best == c_sub:
                op[i][j] = "M" if sub_cost == 0 else "S"
            elif best == c_del:
                op[i][j] = "D"
            else:
                op[i][j] = "I"

    i, j = m, n
    s = d = ins = 0
    while i > 0 or j > 0:
        cur = op[i][j]
        if cur == "M":
            i -= 1
            j -= 1
        elif cur == "S":
            s += 1
            i -= 1
            j -= 1
        elif cur == "D":
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return EditBreakdown(substitutions=s, deletions=d, insertions=ins, ref_len=m)


def evaluate_predictions_by_category(
    cases: List[Dict[str, Any]],
    predictions: Dict[str, str],
) -> Dict[str, Dict[str, float]]:
    """Aggregate S/D/I and CER grouped by benchmark category."""
    grouped: Dict[str, List[EditBreakdown]] = defaultdict(list)
    for item in cases:
        if "ref_spoken" not in item or item["id"] not in predictions:
            continue
        ref_chars = list(strip_punctuation(item["ref_spoken"]))
        hyp_chars = list(strip_punctuation(predictions[item["id"]]))
        grouped[item["category"]].append(compute_sdi_breakdown(ref_chars, hyp_chars))

    report: Dict[str, Dict[str, float]] = {}
    for cat, items in sorted(grouped.items()):
        tot_s = sum(x.substitutions for x in items)
        tot_d = sum(x.deletions for x in items)
        tot_i = sum(x.insertions for x in items)
        tot_len = max(1, sum(x.ref_len for x in items))
        report[cat] = {
            "count": float(len(items)),
            "cer": round((tot_s + tot_d + tot_i) / float(tot_len), 4),
            "sub": float(tot_s),
            "del": float(tot_d),
            "ins": float(tot_i),
        }
    return report


def format_markdown_table(category_report: Dict[str, Dict[str, float]]) -> str:
    """Format category report as a README-ready Markdown table."""
    lines = [
        "| Category | Samples | CER | Sub | Del | Ins |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cat, stats in category_report.items():
        lines.append(
            f"| `{cat}` | {int(stats['count'])} | {stats['cer']:.2%} | "
            f"{int(stats['sub'])} | {int(stats['del'])} | {int(stats['ins'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "hard_cases_zh_en.jsonl"
    with bench_path.open("r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    guard = TextGuard()
    preds = {c["id"]: guard.process(c["raw"]).normalized_text for c in cases if "ref_spoken" in c}
    report = evaluate_predictions_by_category(cases, preds)
    print(format_markdown_table(report))


if __name__ == "__main__":
    main()
