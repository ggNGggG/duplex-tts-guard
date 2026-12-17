"""Streaming VAD + Barge-in state machine with playback-progress truncation.

Implements key production primitives for full-duplex TTS interaction:
1. Hysteresis-based voice onset / offset gating over 32ms chunks (512 samples
   at 16kHz), preventing brief noise bursts or short backchannels from killing
   active TTS playback.
2. Instant cancellation signal + output-queue flush on confirmed barge-in.
3. Spoken-context truncation based on actually played audio milliseconds so
   the LLM history stays synchronized with what the user actually heard.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional
import numpy as np


class DuplexState(str, Enum):
    IDLE = "idle"
    SPEAKING = "speaking"
    USER_BARGE_IN = "user_barge_in"


@dataclass
class BargeInDecision:
    """Frame-level decision emitted on every 32ms VAD chunk."""

    state: DuplexState
    speech_prob: float
    cancel_tts: bool
    flush_audio_queue: bool
    played_ms: int
    reason: str


class SileroVADWrapper:
    """Thin streaming wrapper around Silero VAD (falls back to energy proxy if absent).

    Uses 512 samples (32ms) at 16kHz or 256 samples (32ms) at 8kHz to match
    Silero VAD v5+ streaming requirements.
    """

    def __init__(self, sample_rate: int = 16000, force_energy_fallback: bool = False) -> None:
        if sample_rate not in (8000, 16000):
            raise ValueError(f"Silero VAD supports 8000 or 16000 Hz, got {sample_rate}")
        self.sample_rate = sample_rate
        self.chunk_samples = 512 if sample_rate == 16000 else 256
        self._model = None
        self._torch = None
        self.backend = "energy_fallback"

        if not force_energy_fallback:
            self._try_load_silero()

    def _try_load_silero(self) -> None:
        try:
            import torch
            from silero_vad import load_silero_vad

            self._torch = torch
            self._model = load_silero_vad()
            self.backend = "silero_vad"
        except Exception:
            self._model = None
            self.backend = "energy_fallback"

    def reset_states(self) -> None:
        if self._model is not None and hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def speech_prob(self, pcm_chunk: np.ndarray) -> float:
        """Compute [0, 1] speech probability for one 32ms float32 audio chunk."""
        if pcm_chunk.size != self.chunk_samples:
            raise ValueError(
                f"Expected {self.chunk_samples} samples for {self.sample_rate}Hz, got {pcm_chunk.size}"
            )
        if self._model is not None and self._torch is not None:
            tensor = self._torch.from_numpy(pcm_chunk.astype(np.float32, copy=False))
            return float(self._model(tensor, self.sample_rate).item())

        # Deterministic RMS proxy for local CPU simulation without PyTorch installed.
        rms = float(np.sqrt(np.mean(np.square(pcm_chunk, dtype=np.float32))))
        return float(1.0 / (1.0 + math.exp(-35.0 * (rms - 0.08))))


class BargeInStateMachine:
    """Hysteresis state machine tolerating brief backchannels while catching real barge-in."""

    def __init__(
        self,
        chunk_ms: int = 32,
        onset_prob: float = 0.55,
        offset_prob: float = 0.35,
        barge_in_confirm_ms: int = 256,
        silence_confirm_ms: int = 480,
    ) -> None:
        self.chunk_ms = chunk_ms
        self.onset_prob = onset_prob
        self.offset_prob = offset_prob
        self.barge_in_chunks = max(1, math.ceil(barge_in_confirm_ms / chunk_ms))
        self.silence_chunks = max(1, math.ceil(silence_confirm_ms / chunk_ms))

        self.state = DuplexState.IDLE
        self._active_voice_streak = 0
        self._silence_streak = 0
        self._played_ms = 0

    def start_assistant_turn(self) -> None:
        """Mark transition into assistant TTS streaming playback."""
        self.state = DuplexState.SPEAKING
        self._active_voice_streak = 0
        self._silence_streak = 0
        self._played_ms = 0

    def step(self, speech_prob: float, tts_playing: Optional[bool] = None) -> BargeInDecision:
        """Advance state machine by one 32ms chunk."""
        if tts_playing is False and self.state == DuplexState.SPEAKING:
            self.state = DuplexState.IDLE

        if self.state == DuplexState.SPEAKING:
            self._played_ms += self.chunk_ms
            if speech_prob >= self.onset_prob:
                self._active_voice_streak += 1
            elif speech_prob < self.offset_prob:
                self._active_voice_streak = 0

            if self._active_voice_streak >= self.barge_in_chunks:
                self.state = DuplexState.USER_BARGE_IN
                self._silence_streak = 0
                return BargeInDecision(
                    state=self.state,
                    speech_prob=speech_prob,
                    cancel_tts=True,
                    flush_audio_queue=True,
                    played_ms=self._played_ms,
                    reason=(
                        f"confirmed barge-in after {self._active_voice_streak * self.chunk_ms}ms "
                        "sustained user voice"
                    ),
                )
            return BargeInDecision(
                state=self.state,
                speech_prob=speech_prob,
                cancel_tts=False,
                flush_audio_queue=False,
                played_ms=self._played_ms,
                reason="speaking (brief vocal cues tolerated below confirm window)",
            )

        if self.state == DuplexState.USER_BARGE_IN:
            if speech_prob < self.offset_prob:
                self._silence_streak += 1
            else:
                self._silence_streak = 0

            if self._silence_streak >= self.silence_chunks:
                self.state = DuplexState.IDLE
                return BargeInDecision(
                    state=self.state,
                    speech_prob=speech_prob,
                    cancel_tts=False,
                    flush_audio_queue=False,
                    played_ms=self._played_ms,
                    reason="user finished barge-in utterance",
                )
            return BargeInDecision(
                state=self.state,
                speech_prob=speech_prob,
                cancel_tts=False,
                flush_audio_queue=False,
                played_ms=self._played_ms,
                reason="listening to interrupting user",
            )

        return BargeInDecision(
            state=self.state,
            speech_prob=speech_prob,
            cancel_tts=False,
            flush_audio_queue=False,
            played_ms=self._played_ms,
            reason="idle",
        )


def truncate_spoken_context(full_text: str, played_ms: int, total_audio_ms: int) -> str:
    """Truncate unplayed assistant text proportionally to what the user actually heard."""
    if not full_text or total_audio_ms <= 0 or played_ms <= 0:
        return ""
    if played_ms >= total_audio_ms:
        return full_text
    ratio = played_ms / float(total_audio_ms)
    cut_idx = max(1, min(len(full_text), int(round(len(full_text) * ratio))))
    return full_text[:cut_idx]
