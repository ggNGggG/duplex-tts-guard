"""Unit tests verifying TextGuard TN/polyphones, BargeInStateMachine, simulator, and metrics."""

from __future__ import annotations

from pathlib import Path
import unittest
import numpy as np

from duplex.barge_in import (
    BargeInStateMachine,
    DuplexState,
    SileroVADWrapper,
    truncate_spoken_context,
)
from duplex.simulator import run_duplex_simulation
from eval.asr_cer_eval import compute_sdi_breakdown, evaluate_predictions_by_category, format_markdown_table
from eval.metrics import compute_cer, compute_wer
from eval.run_cosyvoice_bench import load_cases, run_dry_benchmark
from frontend.text_guard import TextGuard


class TestDuplexTTSGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = TextGuard()
        self.cases_path = Path(__file__).resolve().parents[1] / "benchmarks" / "hard_cases_zh_en.jsonl"

    def test_tn_hard_cases_exact_match(self) -> None:
        cases = load_cases(self.cases_path)
        tn_cases = [c for c in cases if "ref_spoken" in c]
        self.assertEqual(len(tn_cases), 31)
        for item in tn_cases:
            res = self.guard.process(item["raw"])
            self.assertEqual(
                compute_cer(item["ref_spoken"], res.normalized_text),
                0.0,
                msg=f"Mismatch on {item['id']}: {res.normalized_text} vs {item['ref_spoken']}",
            )

    def test_polyphone_hints_generated(self) -> None:
        res = self.guard.process("中国银行行长觉得这个方案还行。")
        self.assertIn("银行[yin2][hang2]", res.annotated_text)
        self.assertIn("行长[hang2][zhang3]", res.annotated_text)
        self.assertIn("还行[hai2][xing2]", res.annotated_text)

    def test_barge_in_ignores_short_backchannel_but_cancels_sustained_speech(self) -> None:
        sm = BargeInStateMachine(chunk_ms=32, onset_prob=0.55, offset_prob=0.35, barge_in_confirm_ms=256)
        sm.start_assistant_turn()

        # Simulate brief 96ms backchannel ("嗯嗯") -> should NOT cancel TTS.
        for _ in range(3):
            dec = sm.step(0.85)
            self.assertFalse(dec.cancel_tts)
            self.assertEqual(dec.state, DuplexState.SPEAKING)
        # Drop back to silence resets streak.
        dec = sm.step(0.10)
        self.assertEqual(dec.state, DuplexState.SPEAKING)

        # Simulate sustained 256ms user barge-in (8 chunks * 32ms) -> cancels & flushes queue.
        for i in range(8):
            dec = sm.step(0.90)
            if i < 7:
                self.assertFalse(dec.cancel_tts)
            else:
                self.assertTrue(dec.cancel_tts)
                self.assertTrue(dec.flush_audio_queue)
                self.assertEqual(dec.state, DuplexState.USER_BARGE_IN)

    def test_vad_energy_fallback_shape_and_truncation(self) -> None:
        vad = SileroVADWrapper(sample_rate=16000, force_energy_fallback=True)
        quiet = np.zeros(512, dtype=np.float32)
        loud = np.full(512, 0.25, dtype=np.float32)
        self.assertLess(vad.speech_prob(quiet), 0.2)
        self.assertGreater(vad.speech_prob(loud), 0.9)

        kept = truncate_spoken_context("您好，本次账单共一百二十元整。", played_ms=500, total_audio_ms=1000)
        self.assertEqual(kept, "您好，本次账单共")

    def test_end_to_end_duplex_simulator(self) -> None:
        sim = run_duplex_simulation(force_energy_fallback=True)
        self.assertEqual(sim.backchannel_false_cancels, 0)
        self.assertTrue(sim.barge_in_triggered)
        self.assertLessEqual(sim.cancel_reaction_ms, 288)
        self.assertEqual(sim.flushed_buffered_chunks, 6)
        self.assertLess(len(sim.kept_spoken_text), len(sim.assistant_full_text))

    def test_sdi_metrics_category_report_and_dry_run(self) -> None:
        self.assertAlmostEqual(compute_wer("hello world test", "hello duck test"), 1.0 / 3.0)
        bd = compute_sdi_breakdown(list("二零二六"), list("二零七"))
        self.assertEqual(bd.substitutions, 1)
        self.assertEqual(bd.deletions, 1)
        self.assertEqual(bd.insertions, 0)

        cases = load_cases(self.cases_path)
        report = run_dry_benchmark(cases)
        self.assertEqual(report["tn_exact_match"], "31/31")
        self.assertEqual(report["polyphone_triggered"], "9/9")

        preds = {c["id"]: self.guard.process(c["raw"]).normalized_text for c in cases if "ref_spoken" in c}
        cat_report = evaluate_predictions_by_category(cases, preds)
        md = format_markdown_table(cat_report)
        self.assertIn("| `license_plate` | 4 | 0.00% |", md)


if __name__ == "__main__":
    unittest.main()
