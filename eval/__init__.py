"""Objective metrics (CER/WER/RTF/TTFA) and streaming TTS benchmark runners."""

from .metrics import BenchmarkSummary, compute_cer, compute_edit_distance, compute_wer, summarize_runs

__all__ = [
    "BenchmarkSummary",
    "compute_cer",
    "compute_edit_distance",
    "compute_wer",
    "summarize_runs",
]
