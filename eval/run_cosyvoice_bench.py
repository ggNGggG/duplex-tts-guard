"""Streaming TTS benchmark & TN ablation runner (supports local --dry-run and GPU Fun-CosyVoice3).

Usage:
  1) Local CPU dry-run (verifies dataset, TextGuard latency, and simulated pipeline):
     python3 -m eval.run_cosyvoice_bench --dry-run

  2) Single-GPU Fun-CosyVoice3 streaming ablation (raw vs TextGuard):
     python3 -m eval.run_cosyvoice_bench \
       --cosyvoice-dir /path/to/CosyVoice \
       --model-dir pretrained_models/Fun-CosyVoice3-0.5B-2512 \
       --prompt-wav assets/prompt_24k.wav \
       --prompt-text "参考音频对应的真实文本。" \
       --load-vllm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

from eval.metrics import compute_cer, summarize_runs
from frontend.text_guard import TextGuard


def load_cases(jsonl_path: Path | str) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def run_dry_benchmark(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Profile TextGuard latency and normalization coverage locally on CPU."""
    guard = TextGuard()
    fe_latencies: List[float] = []
    tn_matched = 0
    tn_total = 0
    poly_matched = 0
    poly_total = 0

    samples_preview: List[Dict[str, str]] = []
    for item in cases:
        t0 = time.perf_counter()
        res = guard.process(item["raw"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fe_latencies.append(elapsed_ms)

        if "ref_spoken" in item:
            tn_total += 1
            cer = compute_cer(item["ref_spoken"], res.normalized_text)
            if cer == 0.0:
                tn_matched += 1
            if len(samples_preview) < 5:
                samples_preview.append(
                    {
                        "id": item["id"],
                        "raw": item["raw"],
                        "normalized": res.normalized_text,
                        "cer_vs_ref": f"{cer:.4f}",
                    }
                )
        if "ref_pinyin_hints" in item:
            poly_total += 1
            if res.matched_polyphones:
                poly_matched += 1

    summary = summarize_runs(fe_latencies, [0.0], [0.0], [0.0])
    return {
        "mode": "dry_run_cpu",
        "total_cases": len(cases),
        "frontend_avg_ms": round(summary.frontend_avg_ms, 4),
        "frontend_p95_ms": round(summary.extra["frontend_p95_ms"], 4),
        "tn_exact_match": f"{tn_matched}/{tn_total}",
        "polyphone_triggered": f"{poly_matched}/{poly_total}",
        "preview": samples_preview,
    }


def run_cosyvoice_ablation(
    cases: List[Dict[str, Any]],
    cosyvoice_dir: Path,
    model_dir: Path,
    prompt_wav: Path,
    prompt_text: str,
    use_guard: bool,
    load_vllm: bool,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run streaming Fun-CosyVoice3 inference to record TTFA, RTF, and peak VRAM."""
    sys.path.insert(0, str(cosyvoice_dir))
    sys.path.insert(0, str(cosyvoice_dir / "third_party" / "Matcha-TTS"))

    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore

    cosyvoice = AutoModel(model_dir=str(model_dir), load_vllm=load_vllm, fp16=True)
    guard = TextGuard()
    out_dir.mkdir(parents=True, exist_ok=True)

    fe_latencies: List[float] = []
    ttfa_list: List[float] = []
    rtf_list: List[float] = []
    sr = cosyvoice.sample_rate

    for item in cases:
        if item.get("category") in ("backchannel", "barge_in"):
            continue
        raw_text = item["raw"]
        t_fe0 = time.perf_counter()
        tts_text = guard.process(raw_text).annotated_text if use_guard else raw_text
        fe_ms = (time.perf_counter() - t_fe0) * 1000.0
        fe_latencies.append(fe_ms)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        first_chunk_ms: Optional[float] = None
        chunks = []
        for out in cosyvoice.inference_zero_shot(
            tts_text, prompt_text, str(prompt_wav), stream=True
        ):
            if first_chunk_ms is None:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                first_chunk_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(out["tts_speech"])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_infer_s = time.perf_counter() - t0
        wav = torch.cat(chunks, dim=1) if chunks else torch.zeros((1, 0))
        audio_dur_s = max(1e-6, wav.shape[1] / float(sr))

        ttfa_list.append((first_chunk_ms or total_infer_s * 1000.0) + fe_ms)
        rtf_list.append(total_infer_s / audio_dur_s)

        tag = "guard" if use_guard else "raw"
        torchaudio.save(str(out_dir / f"{item['id']}_{tag}.wav"), wav.cpu(), sr)

    summary = summarize_runs(fe_latencies, ttfa_list, rtf_list, [0.0])
    peak_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "mode": "cosyvoice3_guard" if use_guard else "cosyvoice3_raw",
        "load_vllm": load_vllm,
        "items": summary.total_items,
        "frontend_avg_ms": round(summary.frontend_avg_ms, 3),
        "ttfa_p50_ms": round(summary.ttfa_p50_ms, 1),
        "ttfa_p95_ms": round(summary.ttfa_p95_ms, 1),
        "rtf_mean": round(summary.rtf_mean, 4),
        "peak_vram_mb": peak_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark streaming TTS & TextGuard.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmarks" / "hard_cases_zh_en.jsonl",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run local CPU TextGuard profiling only.")
    parser.add_argument("--cosyvoice-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--prompt-wav", type=Path, default=None)
    parser.add_argument("--prompt-text", type=str, default="")
    parser.add_argument("--load-vllm", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if args.dry_run or not args.cosyvoice_dir:
        report = run_dry_benchmark(cases)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    raw_report = run_cosyvoice_ablation(
        cases, args.cosyvoice_dir, args.model_dir, args.prompt_wav,
        args.prompt_text, use_guard=False, load_vllm=args.load_vllm, out_dir=args.out_dir,
    )
    guard_report = run_cosyvoice_ablation(
        cases, args.cosyvoice_dir, args.model_dir, args.prompt_wav,
        args.prompt_text, use_guard=True, load_vllm=args.load_vllm, out_dir=args.out_dir,
    )
    print(json.dumps({"raw": raw_report, "guard": guard_report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
