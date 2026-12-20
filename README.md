# OmniDive

**Open-source full-duplex streaming inference stack (vLLM + vLLM-Omni) for low-latency computer use, System 1 robot policies, and unified System 1 + System 2 bimanual manipulation.**

[![Project Page & Live Demo](https://img.shields.io/badge/Project_Page_%26_Live_Demo-dex--gem.ai%2Fomnidive-1E5FC2?style=flat-square)](https://dex-gem.ai/omnidive/)
[![Technical Blog](https://img.shields.io/badge/Technical_Blog-dex--gem.ai-00B4D8?style=flat-square)](https://dex-gem.ai/blog/omnidive-full-duplex-inference/)
[![License](https://img.shields.io/badge/License-Apache_2.0-202846?style=flat-square)](LICENSE)

OmniDive is an open-source full-duplex streaming inference stack built on [vLLM](https://github.com/DexGEM-Lab/vllm) and [vLLM-Omni](https://github.com/DexGEM-Lab/vllm-omni). Keyboard-and-mouse is not the right action space for high-DoF dexterous manipulation — that still needs System 1 + System 2 — but the systems breakthrough behind Skydive-style CUA, full-duplex streaming inference (continuous observation, overlapping action emission, millisecond preemption without dead-time), matters just as much beyond the desktop. OmniDive first reproduces Skydive-style low-latency full-duplex computer use with an open-source model (Qwen4), then applies the same paradigm to System 1 diffusion/flow policies and to unified System 1 + System 2 bimanual manipulation.

- **Project Page & Live Demo:** [dex-gem.ai/omnidive](https://dex-gem.ai/omnidive/) (mirror: [dex-gem.com/omnidive](https://dex-gem.com/omnidive/)) · **Technical Blog:** [dex-gem.ai/blog/omnidive-full-duplex-inference](https://dex-gem.ai/blog/omnidive-full-duplex-inference/)
- **Architecture:** [docs/DESIGN.md](docs/DESIGN.md) · **Wire protocol:** [docs/PROTOCOL.md](docs/PROTOCOL.md) · **API:** [docs/API.md](docs/API.md) · **Benchmarks:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **Companion engine forks:** [vLLM fork](https://github.com/DexGEM-Lab/vllm) · [vLLM-Omni fork](https://github.com/DexGEM-Lab/vllm-omni)

![Request/response versus OmniDive full-duplex streaming inference timeline](docs/assets/omnidive-timeline.svg)

## 1-Minute Mental Model

1. **Screen & web agents (continuous bursts + visual barge-in):** Frames stream in while short generation bursts decode. Complete action lines execute as soon as they parse; material screen changes preempt in-flight bursts and replan on the newest frame.
2. **Action-chunk robot policies (elapsed-step alignment & cold replacement):** Complementary to sampling-level Real-Time Chunking (RTC, Black et al., 2025), the simulator or robot runs continuously while the policy denoises the latest observation. Each arriving chunk starts at index `d` (control steps elapsed since capture), with opt-in `policy_stream_v1` mid-denoise cancellation and full-noise N=3 / 2-tick commit replacement on disturbances.
3. **Bimanual planner + policy supervision:** The System 2 planner answers on physical state changes rather than polling mid-motion, while the System 1 policy runs continuously at 60 Hz and `"done"` claims are gated on 3D object telemetry.

## Quickstart

### 1. Install and run locally (mock backend — no GPU required)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
```

Start the local WebSocket streaming engine with the built-in mock backend:

```bash
python -m skydive.server --backend mock --host 127.0.0.1 --port 8100
```

In a second terminal, stream a frame and read emitted actions using `omnidive.ClientSession`:

```python
import asyncio, io
from PIL import Image
from omnidive import ClientSession, monotonic_ms

async def main():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (32, 96, 192)).save(buf, format="JPEG")
    async with ClientSession("ws://127.0.0.1:8100") as session:
        await session.start("Find the Save button and click it")
        await session.send_frame(1, monotonic_ms(), buf.getvalue())
        async for event in session:
            print(event)
            if event["type"] in {"plan.end", "error"}:
                break

asyncio.run(main())
```

Run the unit test suite:

```bash
pytest -q
```

### 2. Connect to a live vLLM server

Requires Linux, CUDA 12+, an NVIDIA GPU, and a local vision-language checkpoint served on port `8000` (using upstream vLLM or the [DexGEM Lab vLLM fork](https://github.com/DexGEM-Lab/vllm) with `--enable-session-state-reuse`):

```bash
python -m skydive.server \
  --backend openai \
  --base-url http://127.0.0.1:8000 \
  --model qwen4-35b-a3b \
  --host 127.0.0.1 --port 8100
```

### 3. Desktop computer-use agent (`omnidive-cua`)

```bash
pip install -e . -e ./clients -e ./clients/skydive_cua_app
# Offline dry run (zero network calls or input injection):
omnidive-cua --dry-run --pick-window
# Against a running OmniDive endpoint:
export OMNIDIVE_BASE_URL="http://127.0.0.1:8100"
omnidive-cua --pick-window --task "Click the counter once"
```

See [demos/cua_app/README.md](demos/cua_app/README.md) and [demos/cua_app/README_macOS.md](demos/cua_app/README_macOS.md) for OS permissions and HUD controls.

## Package Naming Note (`omnidive` vs `skydive_*`)

Internal engine modules and `/v1/skydive/*` wire routes retain the `skydive` protocol namespace for client compatibility:

| Public Name | Package / Module / Route | Notes |
|---|---|---|
| `omnidive` | `from omnidive import ClientSession, monotonic_ms` | Public Python client shim (`omnidive/client.py`). |
| `omnidive-cua` | CLI installed from `clients/skydive_cua_app/` | Desktop computer-use client (`skydive_cua_app` module). |
| `skydive` | Core engine package (`skydive/`, dist `skydive-omni`) | Server, session loop, preemption, backends (`python -m skydive.server`). |
| `skydive_clients` | Harness package (`clients/skydive_clients/`) | Capture, actuator, and benchmark tasks. |
| `/v1/skydive/*` | HTTP/SSE & WebSocket API paths | Wire routes kept stable for existing clients (see [docs/API.md](docs/API.md)). |

## Benchmarks Summary

Measured on 1× NVIDIA RTX PRO 5000 (72 GB) — see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full conditions and fork measurements:

- **Computer use (Qwen4-35B-A3B-FP8):** 182–200 ms p50 screen-change → click vs 510–589 ms blocking (60/60 targets); 10–106 ms mid-typing dialog interrupt (9/9 vs 0/9); 60.3% vs 13.3% moving-slider tracking.
- **LIBERO-10 robot control (Cosmos 3-Nano on vLLM-Omni):** 49/50 at 19.6 Hz streamed & time-aligned vs 50/50 at 9.2 Hz blocking (2.1× rate); full-noise N=3 cold replacement + 2-tick commit cuts post-jump action age by 200–212 ms median at half the replacement GPU cost; 8-step cancel 17 ms p50 (19 ms p95).
- **DexGEM manipulation model (π0.5) on vLLM-Omni (dual-engine vs JAX, 5-step BF16/SDPA):** policy VRAM **16.8 GB → 7.9 GB**; same-node `/act` end-to-end **101.9 ms p50** (106.5 ms p95) vs JAX **110.7 ms p50** (111.8 ms p95); action parity **19/20** pairs within 0.05 (max abs 0.057); paired physical-perturbation recovery **8/10** vLLM-Omni vs **8/10** JAX (closest-approach difference **1.7 mm**); after placing cancel checkpoints at the prefix layers and the denoising-step boundaries, the DexGEM manipulation model on OmniDive vLLM-Omni achieves a full-path step-boundary cancel median of **12.7 ms** (16.0 ms p95), alongside Cosmos 3-Nano **17 ms p50** (19 ms p95). *(The DexGEM manipulation model is our in-house 60 Hz continuous control policy for bimanual dexterous hands, scheduled for full release in late January.)*
- **Bimanual planner + policy (Qwen4 + DexGEM manipulation model):** 8/10 (banana → basket) and 6/10 (bottle + cap) vs 5/10 and 0/10 reference planner; 0.55 s vs 4.4 s p50; 0 false `"done"` claims.

## Model-Weight Licenses

This repository contains **code only** and redistributes no model weights. External weights used with OmniDive remain governed by their upstream licenses:

- **Qwen4** (e.g., Qwen4-35B-A3B-FP8): governed by the Qwen model license bundled with the checkpoint.
- **Cosmos3-Nano / Cosmos3-Edge**: governed by the NVIDIA Open Model License Agreement.
- **π0.5 (OpenPI / PaliGemma + Gemma)**: OpenPI code is Apache-2.0; checkpoints are governed by the Gemma Terms of Use and OpenPI checkpoint terms.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full upstream & dependency notices.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
