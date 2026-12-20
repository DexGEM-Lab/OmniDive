# OmniDive Benchmarks

All measurements below were collected end to end on **1× NVIDIA RTX PRO 5000 (72 GB)**.
Each row states the exact hardware, model, and protocol condition.

## 1. End-to-End Application Benchmarks

| Domain | Stack & Condition | Measured Result |
|---|---|---|
| **Computer use (reaction)** | Qwen4-35B-A3B-FP8 vision-to-action stream vs screenshot-per-step baseline; 60 targets | Screen change → click **182–200 ms p50** streamed vs **510–589 ms** baseline (**60/60** targets) |
| **Computer use (barge-in)** | Mid-typing dialog interrupt, 9 paired trials | Interrupt latency **10–106 ms**, **9/9** streamed vs **0/9** baseline |
| **Computer use (tracking)** | Moving-slider closed-loop control | **60.3%** time in target range streamed vs **13.3%** baseline |
| **Robot control (LIBERO-10)** | Cosmos3-Nano on vLLM-Omni, 50 episodes (10 tasks × 5 states) | Streamed + elapsed-step aligned **49/50 at 19.6 Hz** vs blocking **50/50 at 9.2 Hz** (**2.1×** wall-clock rate); unaligned streamed drops to **15/50** |
| **Robot control (Edge)** | Cosmos3-Edge on LIBERO, 10 episodes | Streamed + aligned **8/10 at 19.4 Hz** vs blocking **9/10 at 10.2 Hz** |
| **Bimanual planner + policy** | Qwen4-35B-A3B planner (answer-on-change + physical `"done"` gate) + DexGEM manipulation model (60 Hz) in MuJoCo, 10 episodes/task | **8/10** (banana → basket) and **6/10** (bottle + cap) vs **5/10** and **0/10** reference planner; **0.55 s vs 4.4 s** p50 planner latency; **−41%** supervision checks; **0** false `"done"` claims |

## 2. vLLM Persistent Sessions ([vLLM fork](https://github.com/DexGEM-Lab/vllm))

Opt-in `--enable-session-state-reuse` retains a scheduler-owned sequence across strictly-appending turns on Qwen4-35B-A3B-FP8 (GDN + PLE + QSA hybrid state, 1× RTX PRO 5000).

| Experiment | Condition | Measured Result |
|---|---|---|
| **Async persistent sessions + MTP verify** | 12-turn workload, async scheduler, 230,400 px / full 720p, off → on | 230,400 px: TTFT p50/p95 **106.8/147.5 → 94.1/102.6 ms**, total **149.6/188.7 → 129.3/143.8 ms** (**−13.6%**); 720p: TTFT **169.5/205.3 → 130.9/165.3 ms**, total **218.8/261.7 → 189.6/214.6 ms** (**−13.3%**); 3/3 same-split top-5 bitwise equal, 18/18 MTP slot maps |
| **Committed boundary rollback** | Interrupted suffix rewind without re-prefill (GDN/PLE/QSA), 36 tokens / HTTP probe | Rollback **24.9/25.2 ms p50/p95**; next TTFT **73.8/76.6 vs 74.7/78.9 ms** (matched idle gaps); 3/3 same-split GPU cases top-5 bitwise equal |
| **Prefill CUDA graph grid expansion** | 30 appends/condition, 220 visual tokens (~242-token deltas), graph grid raised ≤128 → 256/512 | TTFT p50/p95 **99.1/111.4 → 66.0/98.6 ms**; total **132.1/147.8 → 109.3/135.8 ms** (**−17.3%**); MTP acceptance length **3.40** unchanged |
| **Token-native frontier deltas** | 8k prefix, 120 full/native pairs, scheduler-owned frontier hash receipts | Frontend **13.07/16.34 → 6.39/6.83 ms**; strict validation **0.364 → 0.013 ms**; TTFT **73.10/76.65 → 64.30/65.96 ms**; 120/120 exact generated ID match |
| **Boundary-aware private prefill** | 300-turn canary (272 resumed) with deterministic QSA selection (`qsa_stable`) | Fresh 300-turn: TTFT **79/98 ms**, total **117/136 ms**; 272 resumed: TTFT **79/83 ms**, total **117/120 ms** (p50/p95); 79 block-crossing bursts p95 **155 → 94 ms**; 0 errors |
| **Multi-session load & parked footprint** | 300 turns/active × N ∈ {1, 2, 4, 8} × parked ∈ {0, 31}, 1 GPU | Total p50/p95 (0 → 31 parked): N=1 **84.6/106.8 → 84.5/106.5 ms**, N=2 **134.4/178.3 → 138.7/179.8 ms**, N=4 **200.2/275.4 → 211.9/338.9 ms**, N=8 **287.0/417.3 → 276.3/374.2 ms**; parked KV footprint **0.45 GB** (short) / **0.67 GB** (8k); N=8 fairness **1.03** |
| **Visual barge-in: material changes only** | 1,200-row trace replay + 48/48 unforced control | Skipping unchanged frames saved **86.1–86.9 ms**; uninterrupted burst p50/p95 **111.1/129.8 ms**; control **48/48** (DOM p50 **162.6–163.4 ms**) |
| **QSA head-and-tail retention (opt-in)** | 16k-context CUA 300-burst trace (max parked frontier 6,325 tokens) | Bounded parked footprint for long-context servers (55% parked-memory reduction at 100k context; 16k CUA stays below the 8,704-token eviction threshold) |

## 3. vLLM-Omni Policy Streaming ([vLLM-Omni fork](https://github.com/DexGEM-Lab/vllm-omni))

Opt-in `policy_stream_v1` step-boundary cancellation and full-noise cold replacement (complementary to sampling-level Real-Time Chunking, Black et al., 2025) on 1× RTX PRO 5000.
The **DexGEM manipulation model** is our in-house 60 Hz continuous control policy for bimanual dexterous hands, scheduled for full release in late January.

| Experiment | Condition | Measured Result |
|---|---|---|
| **Cancel-and-replace retirement** | Deployed-path live abort probes: Cosmos 3-Nano (8-step) over `policy_stream_v1` & DexGEM manipulation model (π0.5, 5-step BF16/SDPA, 4-layer prefix + denoising-step boundaries) | **Cosmos 3-Nano (8-step):** **17 ms p50 (19 ms p95)** — abort signal → worker retirement over `policy_stream_v1` (vs 277 ms full inference; 16/16 `done`, 5/5 supersessions fenced). **DexGEM manipulation model (π0.5, 5-step BF16/SDPA):** after placing cancel checkpoints at the prefix layers and the denoising-step boundaries, the DexGEM manipulation model on OmniDive vLLM-Omni achieves a full-path step-boundary cancel median of **12.7 ms (16.0 ms p95)** — preemption trigger through `POST /act/cancel` → confirmed in-flight `/act` boundary retirement with zero stale actions emitted and next chunk served on fresh observations |
| **DexGEM manipulation model (π0.5) dual-engine parity & recovery (vLLM-Omni vs JAX)** | 60K checkpoint, 5-step BF16/SDPA (OpenPI camera order, batched BF16 SigLIP, SDPA, BF16 AdaRMS/residual, FP32 RoPE), same-node & interleaved 10 vs 10 physical-perturbation evaluation | Policy VRAM **16.8 GB → 7.9 GB**; same-node `/act` end-to-end **101.9 ms p50 / 106.5 ms p95** vs JAX **110.7 ms p50 / 111.8 ms p95** (20 samples/arm); action parity **19/20 pairs within 0.05** (max abs **0.057**); paired physical-perturbation recovery **8/10** vLLM-Omni vs **8/10** JAX (closest-approach difference **1.7 mm**); step-boundary preemption **12.7 ms p50 (16.0 ms p95)** |
| **Closed-loop calm vs disturbed (Nano N=8)** | LIBERO tasks 0–1 × 5 states, scripted mid-episode 12 cm disturbance | Calm: legacy **10/10**, urgent-only **10/10**; disturbed: stale post-jump actions **9–14 → 0**, fresh response **9 → 7–9 ticks** |
| **Exact text-KV reuse (Nano)** | Matched 4-step replacement probes on Cosmos3-Nano | Median replacement latency **155.4 → 140.4 ms** with bitwise-equal actions |
| **Full-noise N=3 cold replacement + 2-tick commit packet** | Paired disturbed LIBERO across 3 evaluation sets (`n = 180` pairs: 80 tasks 0–1 + 80 held-out tasks 2–3 + 20 ABBA confirmation) | Post-jump action age **−200.5 to −212.0 ms** median (**10 → 6 ticks**, sign `p < 1e-4`), replacement compute **252 → 116–119 ms** (**~2× faster**), stale post-jump actions **1.49 → 0.45** (held-out tasks) and **0.95 → 0.30/ep** (ABBA confirmation), interrupted GPU **1,039 → 415 ms/ep**; pooled success **+8.3 pts** raw (`p = 0.036`, random-effects **+10.9 pts**, 95% CI `[−3.3, +25.2]`) |
