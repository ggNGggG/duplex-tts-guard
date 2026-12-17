# duplex-tts-guard

面向真实语音助手 / 车载座舱场景的 **抗幻觉中文前端 + 流式大模型 TTS 基准评测 + 全双工打断（Barge-in）状态机** 开源工程脚手架。

> **设计动机**：端到端 Speech-LLM（如 `Fun-CosyVoice3`、`Qwen3-TTS`、`Moshi`）虽然具备极强的零样本音色克隆与拟人韵律，但在生产落地仍面临三大工程死穴：
> 1. **数字 / 车牌 / 金额 / 多音字幻觉**：概率采样容易在关键播报上出错；
> 2. **TTFA 首包延迟拆解与并发 Profiling 缺失**：仅看整句 RTF 会掩盖真实的首包卡顿；
> 3. **全双工打断状态与上下文同步缺失**：如何容忍“嗯嗯”短附和、并在真打断时毫秒级清空播放队列且截断未播文本历史。

## 仓库架构

```text
Text Input ──▶ [frontend/text_guard.py] (确定性TN正则 + 多音字注音约束, <0.1ms)
                     │
                     ▼
               [eval/run_cosyvoice_bench.py] (Fun-CosyVoice3 流式推理 / vLLM)
                     │
                     ├──▶ 流式音频 Chunk ──▶ Output Queue
                     │                          ▲
User Mic (32ms) ──▶ [Silero VAD] ──▶ [duplex/barge_in.py] (滞回防误触 + Cancel + 播放截断)
```

## 快速在本地 CPU 跑通全套测试、全双工仿真与分类评测

仓库内置零外部大模型依赖的确定性前端、全双工状态机仿真器与 `benchmarks/hard_cases_zh_en.jsonl`（50 条覆盖日期时间、新能源车牌、温度、400 热线、分数百分比、金额、验证码、多音字、中英混读单位与全双工插话测试样本）：

```bash
python3 -m unittest discover -s tests -v
python3 -m eval.run_cosyvoice_bench --dry-run
python3 -m eval.asr_cer_eval
python3 -m duplex.simulator
```

## 单卡 GPU（如 4090 / A100）跑通 `Fun-CosyVoice3` 消融压测

```bash
# 安装 GPU 推理与 Silero VAD 依赖后，对比 Raw vs TextGuard 效果与 TTFA/RTF
python3 -m eval.run_cosyvoice_bench \
  --cosyvoice-dir /path/to/CosyVoice \
  --model-dir pretrained_models/Fun-CosyVoice3-0.5B-2512 \
  --prompt-wav assets/prompt_24k.wav \
  --prompt-text "参考音频对应文本。" \
  --load-vllm
```

## 实测对比模板（单卡跑完后填入真实结果）

| 配置版本 | 前端耗时 | TTFA P50 / P95 | 整句 RTF | 显存峰值 | 硬骨头测试集 CER |
| --- | --- | --- | --- | --- | --- |
| `TextGuard` + 本地全双工仿真（CPU） | `< 0.1 ms` | — | — | `0 MB` GPU | `31/31` TN 规范化命中 |
| `Fun-CosyVoice3` 原生直出（PyTorch） | `0 ms` | `待补` | `待补` | `待补` | `待补` |
| `Fun-CosyVoice3` + `TextGuard`（`vLLM`） | `待补` | `待补` | `待补` | `待补` | `待补` |

## 工程模块说明

- `frontend/text_guard.py`：纯正则与公开词典级中文 TN + 多音字 `[pin1][yin1]` 注音接口，零敏感数据、无额外显存开销；
- `duplex/barge_in.py` & `duplex/simulator.py`：`Silero VAD` 流式封装（`32 ms` / `512` samples @ `16 kHz`）+ `onset/offset` 滞回状态机 + 按实际播放毫秒数截断 LLM 未播文本的端到端仿真；
- `eval/metrics.py`、`eval/asr_cer_eval.py` & `eval/run_cosyvoice_bench.py`：精确 S/D/I 编辑距离分解、分类 CER Markdown 报表生成与单卡流式 TTFA/RTF/显存对比压测脚本。
