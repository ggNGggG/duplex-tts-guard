"""Runnable full-duplex interaction simulator over 32ms streaming PCM frames.

Demonstrates how a streaming TTS assistant turn interacts with SileroVADWrapper
and BargeInStateMachine: tolerating short user backchannels ("嗯嗯") without
aborting playback, while immediately cancelling synthesis, flushing buffered
audio chunks, and truncating unplayed assistant text upon sustained barge-in.

Run locally:
    python3 -m duplex.simulator
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Dict, List
import numpy as np

from duplex.barge_in import (
    BargeInStateMachine,
    DuplexState,
    SileroVADWrapper,
    truncate_spoken_context,
)


@dataclass
class SimulationReport:
    """Summary of one end-to-end streaming full-duplex barge-in simulation."""

    assistant_full_text: str
    total_planned_ms: int
    backchannel_false_cancels: int
    barge_in_triggered: bool
    barge_in_at_ms: int
    cancel_reaction_ms: int
    flushed_buffered_chunks: int
    kept_spoken_text: str
    vad_backend: str


def synthesize_mic_stream(
    total_ms: int = 3200,
    sample_rate: int = 16000,
    backchannel_window_ms: tuple[int, int] = (480, 576),
    barge_in_start_ms: int = 1600,
    barge_in_end_ms: int = 2400,
) -> np.ndarray:
    """Create a deterministic 16kHz test mic stream with backchannel + barge-in."""
    total_samples = int(total_ms * sample_rate / 1000)
    rng = np.random.default_rng(seed=42)
    # Quiet ambient room floor (-45 dBFS)
    pcm = rng.normal(0.0, 0.005, size=total_samples).astype(np.float32)

    t = np.arange(total_samples, dtype=np.float32) / float(sample_rate)
    voice_wave = 0.28 * np.sin(2.0 * np.pi * 220.0 * t) + 0.12 * np.sin(2.0 * np.pi * 440.0 * t)

    bc_s = int(backchannel_window_ms[0] * sample_rate / 1000)
    bc_e = int(backchannel_window_ms[1] * sample_rate / 1000)
    pcm[bc_s:bc_e] += voice_wave[bc_s:bc_e]

    bi_s = int(barge_in_start_ms * sample_rate / 1000)
    bi_e = int(barge_in_end_ms * sample_rate / 1000)
    pcm[bi_s:bi_e] += voice_wave[bi_s:bi_e]
    return np.clip(pcm, -1.0, 1.0)


def run_duplex_simulation(
    assistant_text: str = "您好，本次预约时间为二零二六年十二月十七日十五点零五分，总金额一千二百八十点五零元，请问需要帮您确认提交吗？",
    total_planned_ms: int = 3200,
    barge_in_start_ms: int = 1600,
    buffered_ahead_chunks: int = 6,
    force_energy_fallback: bool = True,
) -> SimulationReport:
    """Simulate chunk-by-chunk playback against live mic VAD monitoring."""
    vad = SileroVADWrapper(sample_rate=16000, force_energy_fallback=force_energy_fallback)
    sm = BargeInStateMachine(chunk_ms=32, onset_prob=0.55, offset_prob=0.35, barge_in_confirm_ms=256)
    mic_pcm = synthesize_mic_stream(total_ms=total_planned_ms, barge_in_start_ms=barge_in_start_ms)

    sm.start_assistant_turn()
    chunk_samples = vad.chunk_samples
    num_chunks = mic_pcm.size // chunk_samples

    backchannel_false_cancels = 0
    barge_in_triggered = False
    barge_in_at_ms = -1
    flushed_chunks = 0
    kept_text = assistant_text

    for idx in range(num_chunks):
        chunk = mic_pcm[idx * chunk_samples : (idx + 1) * chunk_samples]
        prob = vad.speech_prob(chunk)
        cur_ms = (idx + 1) * 32
        dec = sm.step(prob)

        if cur_ms < barge_in_start_ms and dec.cancel_tts:
            backchannel_false_cancels += 1

        if dec.cancel_tts and not barge_in_triggered:
            barge_in_triggered = True
            barge_in_at_ms = dec.played_ms
            flushed_chunks = buffered_ahead_chunks if dec.flush_audio_queue else 0
            kept_text = truncate_spoken_context(assistant_text, dec.played_ms, total_planned_ms)

    reaction_ms = (barge_in_at_ms - barge_in_start_ms) if barge_in_triggered else -1
    return SimulationReport(
        assistant_full_text=assistant_text,
        total_planned_ms=total_planned_ms,
        backchannel_false_cancels=backchannel_false_cancels,
        barge_in_triggered=barge_in_triggered,
        barge_in_at_ms=barge_in_at_ms,
        cancel_reaction_ms=reaction_ms,
        flushed_buffered_chunks=flushed_chunks,
        kept_spoken_text=kept_text,
        vad_backend=vad.backend,
    )


def main() -> None:
    report = run_duplex_simulation()
    payload: Dict[str, object] = {
        "vad_backend": report.vad_backend,
        "backchannel_false_cancels": report.backchannel_false_cancels,
        "barge_in_triggered": report.barge_in_triggered,
        "barge_in_at_ms": report.barge_in_at_ms,
        "cancel_reaction_ms": report.cancel_reaction_ms,
        "flushed_buffered_chunks": report.flushed_buffered_chunks,
        "assistant_full_text": report.assistant_full_text,
        "kept_spoken_text_in_llm_history": report.kept_spoken_text,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
