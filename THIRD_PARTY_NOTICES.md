# Third-Party Notices

OmniDive ([github.com/DexGEM-Lab/OmniDive](https://github.com/DexGEM-Lab/OmniDive)) and its companion forks ([vLLM fork](https://github.com/DexGEM-Lab/vllm), [vLLM-Omni fork](https://github.com/DexGEM-Lab/vllm-omni)) integrate with, adapt schemas from, or run alongside the following third-party open-source projects and externally hosted model weights. This repository does **not** redistribute any model weights.

## Upstream Inference Engines (Forked & Integrated)

| Component | Upstream Repository | License | Usage in OmniDive |
|---|---|---|---|
| **vLLM** | https://github.com/vllm-project/vllm | Apache-2.0 | Forked at https://github.com/DexGEM-Lab/vllm (upstream `LICENSE` preserved) for opt-in persistent strictly-appending sessions (`--enable-session-state-reuse`), committed rollback, QSA retention, and deterministic sparse selection. |
| **vLLM-Omni** | https://github.com/vllm-project/vllm-omni | Apache-2.0 | Forked at https://github.com/DexGEM-Lab/vllm-omni (upstream `LICENSE` preserved) for opt-in `policy_stream_v1` cancel-and-replace policy streaming, worker retirement, and RTC action-latent continuation. |

## Adapted Protocols, Simulators, and Reference Schemas

| Component | Upstream Project | License | Usage in OmniDive |
|---|---|---|---|
| **OpenPI** | https://github.com/Physical-Intelligence/openpi | Apache-2.0 | WebSocket + MsgPack policy-serving wire contract (`skydive/backends/policy.py`, `demos/demo2_cosmos_libero/vllm_omni/libero_openpi_adapter.py`, `vllm_omni/entrypoints/openpi/`). |
| **LIBERO** | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT | Benchmark suite and environment hooks used in `demos/demo2_cosmos_libero/`. Users install LIBERO separately. |
| **NVIDIA Cosmos Framework** | https://github.com/NVIDIA/cosmos-framework | Apache-2.0 (code) | Diffusion-policy model/pipeline schema & Diffusers conversion helpers in `demos/demo2_cosmos_libero/vllm_omni/` (`convert_official_to_diffusers.py`, `convert_lerobot_to_diffusers.py`, `assets/*.json`). |
| **MuJoCo** | https://github.com/google-deepmind/mujoco | Apache-2.0 | Physics simulator backend used by LIBERO and bimanual manipulation demos (`demos/demo2_cosmos_libero/`, `demos/demo3_dexathlon/`). |
| **LeRobot** | https://github.com/huggingface/lerobot | Apache-2.0 | Checkpoint conversion compatibility in `demos/demo2_cosmos_libero/vllm_omni/convert_lerobot_to_diffusers.py`. |

## External Model Weights (Not Bundled)

Model weights are fetched independently by users and remain subject to their
respective upstream license terms:

| Model Family | Typical Use | License / Terms |
|---|---|---|
| **Qwen4** (e.g., Qwen4-35B-A3B-FP8) | Vision-language streaming planner & computer-use agent | Subject to the Qwen model license published with the specific checkpoint release (verify the checkpoint's `LICENSE` file on Hugging Face / ModelScope before commercial or redistributed use). |
| **Cosmos3-Nano / Cosmos3-Edge** | Real-time diffusion action-chunk robot policy | Subject to the NVIDIA Open Model License Agreement (and any checkpoint-specific terms published on Hugging Face by NVIDIA). |
| **π0.5 (Pi0.5 / PaliGemma + Gemma)** | Vision-language-action manipulation policy | OpenPI code is Apache-2.0; π0.5 checkpoints built on PaliGemma / Gemma are subject to the Gemma Terms of Use and OpenPI checkpoint terms. |

## Core Python Runtime Dependencies

Installed via `pyproject.toml` (not vendored):
- `aiohttp` (Apache-2.0)
- `httpx` (BSD-3-Clause)
- `numpy` (BSD-3-Clause)
- `Pillow` (MIT-CMU / HPND)
- `websockets` (BSD-3-Clause)
- Optional: `fastapi` (MIT), `uvicorn` (BSD-3-Clause), `msgpack` (Apache-2.0), `pytest` / `pytest-asyncio` (MIT / Apache-2.0)
