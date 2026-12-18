# Cosmos3 LIBERO → vLLM-Omni v0.34.0

Serve the **official NVIDIA Cosmos3-Nano LIBERO-10 `iter2000`** policy first.
The **LeRobot Cosmos3-Edge LIBERO** (`4.56B`, 97.95% 4-suite avg) and
**LeRobot Cosmos3-Nano LIBERO** (`16.45B` / 16.5B in LeRobot docs, 97.90%
4-suite avg) community policies are the four-suite alternatives. All three use
the native Cosmos3 action denoising path and return one normalized `[16,10]`
chunk per OpenPI WebSocket request. NVIDIA's reported 95.1% LIBERO-10 and
LeRobot's reported four-suite means were measured in their own evaluation
harnesses, not with this bridge.

## 1. Fetch and convert on CPU

Run from the bridge worktree root. Choose a local SSD; below, `$WORK` is the
only location for downloads, converted models, and conversion environments.
`hf` is the Hugging Face Hub CLI; `uv` is needed for the official exporter.

```bash
export BRIDGE="$PWD/demos/demo2_cosmos_libero/vllm_omni"
export WORK=/path/to/workdir
export FRAMEWORK="$WORK/cosmos-framework"
export HF_HOME="$WORK/hf-cache" HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$WORK/models"
git clone https://github.com/NVIDIA/cosmos-framework.git "$FRAMEWORK"  # if absent
git -C "$FRAMEWORK" checkout 4ccd466679487ff2f157af4f4e90eec7971e2921
```

### Primary: official NVIDIA Nano LIBERO-10

```bash
hf download nvidia/cosmos3-nano-libero10-sft-exports \
  --revision 8bf6d86936509b9395035b1933926ed7ed0331d4 \
  --include 'iter2000/*' --local-dir "$WORK/nano-source"
# Optional: pre-cache the exact VAE files that the exporter will open.
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  vae/config.json vae/diffusion_pytorch_model.safetensors

# In a separate NVIDIA cosmos-framework environment, not the Omni server image.
# This uses NVIDIA's documented framework dependency group (CUDA wheels can
# import on a CPU host; no NVIDIA device is passed to the exporter).
(cd "$FRAMEWORK" && uv sync --python 3.13 --extra train --group cu130-train)
export CONVERT_PY="$FRAMEWORK/.venv/bin/python"
# Preflight the installed Diffusers build before exporting large weights.
"$CONVERT_PY" -c 'from diffusers import Cosmos3OmniTransformer; import diffusers as d; assert hasattr(d, "Cosmos3OmniPipeline") or hasattr(d, "Cosmos3OmniDiffusersPipeline")'
```

If the Diffusers imports fail, use [NVIDIA's Cosmos3 Diffusers setup](https://github.com/NVIDIA/cosmos-framework/blob/4ccd466679487ff2f157af4f4e90eec7971e2921/.agents/skills/cookbooks/cosmos3/README.md#diffusers),
which installs `diffusers @ git+https://github.com/huggingface/diffusers.git`
into the **conversion** environment (`uv pip install --python "$CONVERT_PY"
'diffusers @ git+https://github.com/huggingface/diffusers.git'`). Do not change
Diffusers in the Omni image. If using a prebuilt framework environment with
these imports, point `CONVERT_PY` at its Python instead.

```bash
"$CONVERT_PY" "$BRIDGE/convert_official_to_diffusers.py" \
  "$WORK/nano-source/iter2000" "$WORK/models/nano-libero10" --framework "$FRAMEWORK"
```

The wrapper validates that all seven shards are present, hides CUDA devices,
and calls NVIDIA's public entry point (implementation under `tools/export/`):

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH="$FRAMEWORK" "$CONVERT_PY" \
  -m cosmos_framework.scripts.convert_model_to_diffusers \
  --checkpoint-path "$WORK/nano-source/iter2000" -o /path/to/new-diffusers-dir \
  --distilled-scheduler off --max-load-size-gib 8
```

Use the wrapper rather than the raw command if you want the stats copied and
the completed directory published only after component checks. `iter2000/`
is already an EMA BF16 HF export (31,499,212,848 bytes across seven tensor
files), **not** a DCP checkpoint despite the training path in `checkpoint.json`.
NVIDIA's exporter calls `AutoencoderKLWan.from_pretrained` with
`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `subfolder="vae"`, `torch_dtype=bfloat16`
(the source VAE weight file is ~2.82 GB). It also fetches tokenizer/config
assets and, when needed, the vision sidecar from `Qwen/Qwen3-VL-8B-Instruct`.
Expected output: `model_index.json`, `transformer/{config.json,*.safetensors}`,
`vae/{config.json,diffusion_pytorch_model.safetensors}`,
`scheduler/scheduler_config.json`, `text_tokenizer/`, and any vision sidecar.
Budget **100+ GB free** with weight caches (more if framework wheels or the
Qwen vision source are uncached), and start with **32 GiB host RAM**. The 8 GiB
flag is a transformer staging budget, not an RSS cap. Allow tens of minutes
with a local SSD, plus network time; neither peak RSS nor time was measured.

### Secondary: community LeRobot LIBERO (Edge 4.56B or Nano 16.45B)

LeRobot checkpoints must **not** go through `cosmos-framework`'s
`convert_model_to_diffusers`. `convert_lerobot_to_diffusers.py` bypasses
`cosmos-framework` and Torch entirely, remapping LeRobot MoT/action/VAE/vision
tensors directly into the Diffusers skeleton expected by vLLM-Omni
(`Cosmos3EdgeVFMTransformer` for Edge, `Cosmos3VFMTransformer` for Nano) and
preserving LeRobot's native `policy_postprocessor.json`,
`policy_postprocessor_step_0_unnormalizer_processor.safetensors`, and
`policy_preprocessor.json` verbatim.

```bash
python3 -m venv "$WORK/client-venv"
"$WORK/client-venv/bin/pip" install -i https://mirrors.aliyun.com/pypi/simple \
  numpy msgpack 'websockets>=12' safetensors pillow pytest

# Edge (4.56B params, 1,188 tensors, 97.95% 4-suite avg)
hf download lerobot/Cosmos3-Edge-Policy-LIBERO \
  --revision 9d4de4350e416c12babc9a42db01ab0c5df9f82f \
  --include 'model.safetensors' 'config.json' 'tokenizer/*' 'policy_postprocessor*' 'policy_preprocessor.json' \
  --local-dir "$WORK/edge-source"
"$WORK/client-venv/bin/python" "$BRIDGE/convert_lerobot_to_diffusers.py" \
  --backbone edge "$WORK/edge-source" "$WORK/models/edge-libero" > "$WORK/edge-mapping.tsv"

# Sibling Nano (16.45B params, 1,356 tensors, 97.90% 4-suite avg)
hf download lerobot/Cosmos3-Nano-Policy-LIBERO \
  --revision 29563132da0815a4e034435ca55aaaf061ecb5ba \
  --include 'model.safetensors' 'config.json' 'tokenizer/*' 'policy_postprocessor*' 'policy_preprocessor.json' \
  --local-dir "$WORK/lerobot-nano-source"
"$WORK/client-venv/bin/python" "$BRIDGE/convert_lerobot_to_diffusers.py" \
  --backbone nano "$WORK/lerobot-nano-source" "$WORK/models/lerobot-nano-libero" > "$WORK/lerobot-nano-mapping.tsv"
```

`--backbone auto` (default) detects Edge vs Nano from `config.json` or the
safetensors header. The converter also accepts a weight file or HF cache; use
`--assets-dir` when `config.json`, tokenizer, and processors are not beside the
weights. Both released LIBERO checkpoints **contain** Wan2.2 VAE weights: no
VAE download is needed. Only for a source with *zero* VAE tensors, pass
`--download-base-vae` to fetch
`nvidia/Cosmos3-Edge@09e9b1216e26fbd0e7e3e8472b0b5e5953335c81`'s `vae/config.json`
and `vae/diffusion_pytorch_model.safetensors`, or download those exact files
into a local snapshot and use `--base-vae <snapshot>`. A partial VAE is
rejected rather than mixed.

The audit beside the output (`<model>.audit.json`) records the detected
backbone, LeRobot parameter count, every source key, dtype, shape, target, and
exception. `--header-only` takes an HTTP Range prefix instead of a completed
file. `--allow-missing` accepts exact extra source keys (skip) or
`component/target.key` entries (allow missing), never globs or shape/dtype
mismatches.

## 2. Serve one checkpoint on the RTX PRO 5000

Use NVIDIA Container Toolkit and a compatible host driver. Use a 72 GB RTX PRO
5000 for Nano; if uncomfortably close to the memory limit, serve Edge. Set
`SOURCE=lerobot` for either LeRobot conversion (`MODEL=edge-libero` or
`MODEL=lerobot-nano-libero`). The same YAML selects `cosmos3_policy` with
`domain_id=5`, UniPC (`FlowUniPCMultistepScheduler`), `flow_shift=5.0`, and
`guidance_scale=1.0`; `--stage-overrides` sets `policy_variant` in the OpenPI
handshake. The commands patch only the **disposable container's** vLLM-Omni
install; no checkout is modified.

```bash
SOURCE=official                      # official or lerobot
MODEL=nano-libero10                  # official: nano-libero10; lerobot: edge-libero or lerobot-nano-libero
OVERRIDES=$(printf '{"0":{"model_config":{"policy_server_config":{"policy_variant":"%s"}}}}' "$SOURCE")

docker run --rm --gpus 'device=0' --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$WORK/models:/models:ro" -v "$BRIDGE:/bridge:ro" -v "$FRAMEWORK:/framework:ro" \
  -e MODEL="$MODEL" -e OVERRIDES="$OVERRIDES" -e PYTHONPATH=/framework:/bridge \
  --entrypoint bash vllm/vllm-omni:v0.34.0 -lc '
    set -e
    python /bridge/install_libero_openpi_adapter.py
    python -c "import torch; from libero_openpi_adapter import build_libero_scheduler as s; print(s(8, 5., torch.device(\"cpu\")).timesteps)"
    exec vllm serve "/models/$MODEL" --omni --host 0.0.0.0 --port 8000 \
      --init-timeout 1800 --robot-openpi-idle-timeout 0 \
      --deploy-config /bridge/cosmos3_policy_libero.yaml --stage-overrides "$OVERRIDES"
  '
```

The framework supplies the native flow solver, not a second inference server.
The adapter imports `FlowUniPCMultistepScheduler` from its **current path**,
`cosmos_framework.generation.diffusion.solvers.unipc`, in the pinned source
above. Omni's stock RoboLab path imports the former path and uses a different
framework revision. The command checks the solver before loading the model.

The deploy YAML sets `model_config.action_dim: 64` separately from the OpenPI
handshake's 10 meaningful action channels. Omni v0.34 recursively searches the
model config; without the top-level value it finds the nested handshake width
and builds projections too small to load the trained 64-channel weights.

## Streaming through the engine

For vision-only multi-camera sessions, set `synchronized_cameras` to the list
of camera names and `require_state` to `false` in `session.start.config`.
Each camera in one capture must carry the same `frame_id`; the policy session
will not dispatch a mixture of captures. `obs_t_capture_ms` is the oldest camera
capture time in the synchronized set. A model-specific `OpenPIWSBackend`
subclass may override `build_request` to construct its OpenPI observation while
retaining the engine's connection, scheduling and chunk event handling. The
OpenPI backend removes a singleton batch dimension from `[1,16,10]` before
emitting the protocol's `[16,10]` `policy.chunk`.

With LIBERO installed and the official server running, the comparison driver
starts its own policy-mode engine on port 8100 and writes `results.json` and a
representative agentview MP4 for each mode:

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYOPENGL_PLATFORM=egl \
  python demos/demo2_cosmos_libero/streamed_eval.py \
  --stats "$WORK/models/nano-libero10/libero_native_frame_wise_relative_rot6d.json" \
  --output "$WORK/outputs/streamed-eval" --steps 8 --exec-horizon 8 --align elapsed
```

The defaults evaluate tasks 0 and 1, five initial states each, in both modes;
8 steps are an experimental speed setting for this non-distilled model, while
the script's 30-step default preserves the official denoising count. On the
measured GPU, 30 steps exceeded the entire 16-tick lookahead, so elapsed-aligned
streaming discarded fully stale chunks. `--max-chunk-age-ms` sets the wall-age threshold. Stale chunks are dropped;
when blocking control is waiting with an empty queue, the driver re-renders the
unchanged simulator state before requesting a fresh chunk. Streaming control
continues at 20 Hz with zero-relative-pose hold commands (retaining the last
gripper command) when its queue is empty. Hold steps are logged separately and
have no policy-observation age. Blocking control pauses while inference runs.
`--mode blocking|streamed|both`, `--steps`, and `--exec-horizon` allow matched
cohorts. With `--align zero` a new chunk starts at index 0; `--align elapsed`
(the default) starts at its current simulator tick minus capture tick and discards fully stale
chunks at 16 ticks. The horizon caps actions executed after that offset. The
producer uses lossless, low-compression PNG and an absolute 20 Hz schedule;
results record sent and superseded observations. For each policy action, the
driver records wall-clock age and the number of actual simulator control steps
since capture. These differ during blocking inference
because the simulator is paused; 20 Hz means 50 ms per nominal step.

## 3. Client-side processing and smoke-test

**Do not mix pre/post-processing between `official` and `lerobot` checkpoints.**
Select the checkpoint source explicitly with `--source official|lerobot`; the
client validates the OpenPI handshake `policy_variant` and rejects mismatched
stats files or prompt options.

In another terminal, set `WORK` and `BRIDGE` as above and create
`$WORK/client-venv` if not already present.

### 3a. Official NVIDIA route (`--source official`)

- **Action unnormalizer:** `libero_native_frame_wise_relative_rot6d.json`
  copied from `cosmos_framework/data/generator/action/normalizer_stats/`. Uses
  `global_raw.q01/q99` (not `global`) with `np.maximum(q99 - q01, 1e-6)` clamp.
- **Prompt:** Structured JSON with viewpoint sentences appended to
  `actions[0].description`, `cinematography.framing` set to the concat-view
  template, and the trailing `The video is 0.8 seconds long and is of 20 FPS.`
  sentence (pass `--native-json-only` to omit the sentence and match the
  audited native JSON branch).
- **Images:** Raw simulator 256×256 RGB frames rotated 180° (`rotate_180=True`)
  and concatenated `[agentview | wrist]` to 256×512.

```bash
"$WORK/client-venv/bin/python" "$BRIDGE/cosmos3_libero_client.py" \
  --source official \
  --stats "$WORK/models/nano-libero10/libero_native_frame_wise_relative_rot6d.json"
# Optional speed probes: --steps 8, --steps 10, --steps 15, or COSMOS3_LIBERO_STEPS=15.
# Optional real raw HWC 256x256 frames: --agentview agentview.png --wrist wrist.png --prompt '...'
```

### 3b. LeRobot route (`--source lerobot`, Edge and Nano)

- **Action unnormalizer:** The checkpoint's own
  `policy_postprocessor_step_0_unnormalizer_processor.safetensors` +
  `policy_postprocessor.json` (LeRobot `QUANTILES` format, flat `action.q01` /
  `action.q99` tensors, `eps=1e-8`, zero-span replacement
  `where(span == 0, eps, span)` per `lerobot/src/lerobot/processor/normalize_processor.py:389-404`) —
  **never** `libero_native_frame_wise_relative_rot6d.json`.
- **Prompt:** Built from `policy_preprocessor.json` (`cosmos3_prompt_processor`
  per `lerobot/src/lerobot/policies/cosmos3/processor_cosmos3.py:461-490`):
  viewpoint description goes in `cinematography.framing`, `actions[0].description`
  is only the task text with terminal punctuation, and **no** duration/FPS text
  sentence is appended after the JSON.
- **Inference settings:** `domain_id=5`, UniPC (`FlowUniPCMultistepScheduler`),
  `sampling_shift=5.0`, `guidance_scale=1.0`, `fps=20`, `chunk_size=16`.
- **Images:** Pass `rotate_180=True` for raw simulator frames; pass
  `rotate_180=False` when feeding frames from LeRobot's LIBERO env (which
  already flips both cameras 180°).

```bash
MODEL=edge-libero  # or lerobot-nano-libero
"$WORK/client-venv/bin/python" "$BRIDGE/cosmos3_libero_client.py" \
  --source lerobot \
  --stats "$WORK/models/$MODEL/policy_postprocessor_step_0_unnormalizer_processor.safetensors" \
  --preprocessor "$WORK/models/$MODEL/policy_preprocessor.json"
```

`--stats` for `--source lerobot` also accepts `policy_postprocessor.json` or
the converted model directory directly. For both routes, `postprocess_actions`
performs exactly one unnormalization (no clipping on pos/rot6d), projects the
two-column rot6d via SVD→SO(3)→axis-angle, and clamps gripper `1 - 2g` to
`[-1, 1]`. Execute the resulting 7-D commands at 20 Hz without overlapping
requests on one WebSocket connection.

### 3c. LIBERO simulator environment pin (`mujoco==2.3.7`)

Pin **`mujoco==2.3.7`** (with `robosuite==1.4.1`, matching NVIDIA's official
eval setup in `cosmos-framework/docs/action_policy_libero_posttrain.md:119`):

```bash
uv pip install "robosuite==1.4.1" "mujoco==2.3.7"
```

Newer MuJoCo releases shift contact-rich LIBERO task success rates. Do not rely
on LeRobot's default lockfile for LIBERO evaluation (`lerobot/uv.lock` resolves
`mujoco==3.3.7` on Linux and `3.8.1` on macOS).

## 4. Contracts, evidence, and first GPU checks

- **OpenPI dispatch.** In tag `v0.34.0` (`06a2882`), `entrypoints/openpi/serving.py`
  puts observations into `extra_args.robot_obs`. Unmodified Cosmos3 checks this
  *before* generic `action_mode: policy`, entering the DROID builder even when
  `domain_name: libero` is set. That builder still reads proprioception with
  `use_state: false`, and its postprocessor slices history and flips gripper.
  The opt-in adapter bypasses only that path, preserves the JSON caption,
  tweaks latent cropping and chooses the fresh native flow scheduler, then
  returns the unmodified normalized action latents without video decode. The
  existing native transformer, masks and denoising loop remain in use. The WebSocket
  `sampling_params.num_inference_steps` override reaches the **generic** path;
  stock RoboLab reads a different `extra_args` field. FPS uses `frame_rate: 20`
  and `fps: 20`; `action.py` resolves `domain_name: libero` to 5. Model projection
  width remains 64, with 10 meaningful channels and no action history/state.
- **Image resize/pad.** The server adapter reproduces `reflection_pad_to_target`:
  antialiased bicubic resize of 256×512 to 160×320, reflect-pad 32 rows at the
  bottom to 192×320, and crop padding in latent space.
- **Verified LeRobot → Diffusers mappings (PR #5134 reconciliation).** Both
  mappings were reconciled against `huggingface/lerobot` PR #5134
  (`src/lerobot/policies/cosmos3/modeling_cosmos3.py`), vLLM-Omni v0.34.0
  (`pipeline_cosmos3.py:_remap_ckpt_key`, `transformer_cosmos3.py`,
  `transformer_cosmos3_edge.py`), and live HTTP Range safetensors headers:
  - **Edge (`lerobot/Cosmos3-Edge-Policy-LIBERO@9d4de435...`, 4,563,688,396
    params / 4.56B):** **1,188** one-to-one tensors against
    `nvidia/Cosmos3-Edge-Policy-DROID@acdc72b2...` (549 transformer, 196 Wan2.2
    VAE, 443 vision/projector). `transformer/config.json` sets
    `backbone_type="cosmos3_edge_nemotron_dense"` (`Cosmos3EdgeVFMTransformer`).
  - **Nano (`lerobot/Cosmos3-Nano-Policy-LIBERO@29563132...`, 16,454,213,580
    params / 16.45B):** **1,356** one-to-one tensors against
    `nvidia/Cosmos3-Nano-Policy-DROID@c119c87d...` (809 transformer, 196 Wan2.2
    VAE, 351 Qwen3-VL vision encoder with `mot_backbone.model.visual.` stripped).
    The 4 `time_embedder.linear_{1,2}.{weight,bias}` tensors stay `F32` (per
    `modeling_cosmos3.py:952` `_keep_in_fp32_modules`; vLLM-Omni casts
    `time_embedder` to `float32` in `transformer_cosmos3.py:2490` whereas
    Nano-DROID saved them in `BF16`). `transformer/config.json` omits
    `backbone_type` so `resolve_cosmos3_transformer_cls` dispatches to
    `Cosmos3VFMTransformer`.
  - **Domain projections & MoT:** Both LeRobot (`modeling_cosmos3.py:1366,1394`)
    and vLLM-Omni (`transformer_cosmos3.py:317,348`) view `DomainAwareLinear.fc`
    as `[B, input_size, output_size]` (no transpose). Every non-`lm_head`
    transformer key (548 Edge, 808 Nano) maps cleanly through vLLM-Omni's
    `_remap_ckpt_key`; `lm_head.weight` and the vision sidecar are kept for
    Diffusers parity and skipped during VAE-conditioned policy inference.
- **Still to verify on target.** Neither full upstream Nano export nor a full
  real-weight LeRobot conversion or GPU model load was run here. Run Nano export
  with the preflight imports, then confirm model loading and a finite 30-step
  chunk on real observations. Compare a fixed-seed conditioned chunk and
  closed-loop LIBERO success against the corresponding native checkpoint;
  tokenizer equivalence, RNG/kernel and latent numerical parity are not implied
  by shape checks. Measure 30/15/10/8-step latency (16 actions at 20 Hz is an
  800 ms chunk) and degradation separately.

CPU tests (no Torch required):

```bash
python3 -m venv .venv
.venv/bin/pip install -i https://mirrors.aliyun.com/pypi/simple \
  numpy pytest msgpack safetensors pillow 'websockets>=12'
.venv/bin/python -m pytest demos/demo2_cosmos_libero/vllm_omni/tests -q
```
