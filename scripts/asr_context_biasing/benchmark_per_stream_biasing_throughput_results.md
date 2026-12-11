# Per-Stream Key-Term Biasing (ktb) Throughput POC

## Question

What throughput drop do we expect when we enable the ktb (key-term biasing) feature — including requests that have no trie?

## Setup

- **Model:** `nvidia/parakeet-tdt-0.6b-v2`, bfloat16, eval mode
- **Hardware:** A100-SXM4-80GB, MIG `1g.10gb` partition (9.5 GB), GPU 7 device 5 (`MIG-ca85e10f-...`) — matches the production target (H100 ~10 GB MIG)
- **Data:** MedRad `radai_en` 500-utterance seeded subset (seed 1234, same subset as the earlier MedRad pilot), 0.585 h audio, max utterance 20.1 s
- **Batch size:** 8, matching `scripts/benchmark_sticky_sessions.py` and the MedRad eval
- **Decoding:** `greedy_batch` (`GreedyBatchedTDTInfer`) and `malsd_batch` beam=4 (`BeamBatchedTDTInfer`), CUDA graphs **off** (matches the sticky-sessions method; absolute RTFx is therefore not comparable to `benchmark_decoding_throughput.csv`, which allows CUDA graphs)
- **Timing:** decode-only on pre-encoded audio, 2 warmup + 6 timed passes per case, wall-clock with `torch.cuda.synchronize`; the encoder pass is timed separately (it is case-independent)
- **Trie:** one MedRad key-terms trie, 2770 terms (26,356 states / 77,169 arcs), `context_score=1.0`, `depth_scaling=2.0`, `bpe_mode=case_insensitive`, alpha 0.5 — compile 1.7 s, registration into a `GPUBiasingMultiModel` 3 ms
- **Script:** `benchmark_per_stream_biasing_throughput.py` (same directory); raw numbers in the run output directory (`ktb_poc_results.json`)

## Cases

| Case | Meaning |
|------|---------|
| A `off` | `enable_per_stream_biasing=False` — no biasing code runs |
| B `on_no_trie` | feature enabled, zero tries registered, all stream ids `-1` — the "feature on, request without key terms" case |
| C `on_trie` | feature enabled, one trie registered, all streams mapped to it |
| D `on_mixed` | feature enabled, half of each batch mapped to the trie, half `-1` |

## Results

| Case | decode s | RTFx decode | RTFx full | drop decode | drop full | peak GB |
|------|----------|-------------|-----------|-------------|-----------|--------|
| greedy A `off` | 6.004±0.005 | 350.6 | 167.4 | — | — | 8.55 |
| greedy B `on_no_trie` | 7.276±0.009 | 289.3 | 152.0 | **17.5%** | **9.2%** | 8.57 |
| greedy C `on_trie` | 7.254±0.023 | 290.2 | 152.3 | 17.2% | 9.0% | 8.56 |
| greedy D `on_mixed` | 7.271±0.014 | 289.5 | 152.1 | 17.4% | 9.2% | 8.56 |
| beam4 A `off` | 11.817±0.030 | 178.1 | 115.3 | — | — | 8.56 |
| beam4 B `on_no_trie` | 14.058±0.036 | 149.7 | 102.7 | **15.9%** | **10.9%** | 8.56 |
| beam4 C `on_trie` | 14.142±0.014 | 148.8 | 102.3 | 16.4% | 11.3% | 8.56 |
| beam4 D `on_mixed` | 14.101±0.023 | 149.3 | 102.5 | 16.2% | 11.1% | 8.56 |

Encoder pass (63 batches, shared by all cases): 6.57 s / 6.43 s. Three full runs were executed; decode drops stayed within ±1 percentage point (greedy 17.2–17.8%, beam4 15.6–16.8%).

## Post-merge re-validation (after merging upstream NVIDIA-NeMo/Speech main)

After merging upstream `main` into `key-term-bias-demo` (310 commits, clean 3-way merge; keeps the fork's batch-1 contiguity fix and adds upstream's kernel launch-context guard and reworked `remove_model`), the benchmark was re-run on the same MIG partition:

| Case | decode s | RTFx decode | drop decode |
|------|----------|-------------|-------------|
| greedy A `off` | 6.039±0.013 | 348.5 | — |
| greedy B `on_no_trie` | 7.373±0.006 | 285.5 | **18.1%** |
| greedy C `on_trie` | 7.421±0.010 | 283.6 | 18.6% |
| greedy D `on_mixed` | 7.349±0.012 | 286.4 | 17.8% |
| beam4 A `off` | 12.371±0.041 | 170.1 | — |
| beam4 B `on_no_trie` | 14.400±0.047 | 146.2 | **14.1%** |
| beam4 C `on_trie` | 14.586±0.034 | 144.3 | 15.2% |
| beam4 D `on_mixed` | 14.531±0.029 | 144.8 | 14.9% |

Correctness checks unchanged (greedy B==A 500/500, beam4 B==A 500/500; beam4 mixed-case unmapped drift is 1/250, same known tie-reordering caveat). Peak memory dropped from 8.56 GB to 7.75 GB. The conclusion stands: **enabling ktb costs ~14–19% of decode throughput, paid whether or not the request has a trie**. The merge also requires `lhotse==2.0.1` (the old `2.0.0a3` pin breaks imports).

## Findings

1. **Enabling ktb costs ~16–17% of decode throughput, whether or not the request has a trie.** Case B (feature on, no trie, ids `-1`) pays the same cost as case C (trie active). The cost is the per-step `GPUBiasingMultiModel.advance` — a Triton kernel launch plus full-vocabulary score/state tensors for every beam, every decode step — which runs for `-1` streams too. It is not the trie lookup.
2. **Trie size is free at steady state.** A 2770-term trie (26k states / 77k arcs) adds no measurable decode cost over no-trie (C ≈ B within noise). Trie memory, not compute, is the capacity constraint (see the sticky-sessions results).
3. **End-to-end drop is ~9–11%** because the encoder pass dilutes the decode-only drop. The beam path (larger decode share) sees the larger end-to-end drop.
4. **Feature on + no trie is transcript-identical to feature off:** 500/500 utterances identical for both greedy and beam4. Enabling the feature globally is safe for sessions without key terms — they pay throughput only, not accuracy.
5. **Per-stream isolation holds:** in the mixed case only mapped streams changed transcripts (greedy: 65/250 mapped changed, 0/250 unmapped). One caveat for beam4: 2/250 unmapped transcripts changed vs the unbiased run — likely equal-score tie reordering in the batched beam sort; needs a follow-up check if strict isolation is a requirement.
6. **Memory:** peak 8.56 GB of the 9.5 GB MIG at batch 8 (model 2.41 GB included). The CUDA caching allocator printed OOM-retry warnings (recovered) during beam cases — batch 8 is near the partition limit with per-stream buffers.

## Bug: multi-trie beam decode hang — RESOLVED by merging upstream main

`repro_multi_trie_beam_hang.py` (same directory) reproduces it. Observed with the pre-merge fork (nemo 3.1.0+0025c3213, torch 2.14.0+cu130, `parakeet-tdt-0.6b-v2`, MIG 1g.10gb).

**Trigger (deterministic pre-merge):** `BeamBatchedTDTInfer` with `enable_per_stream_biasing=True`; the SAME compiled trie registered three times into one `GPUBiasingMultiModel` (ids 0, 1, 2) BEFORE any decode; one full decode pass over 8 batches with all streams on id 0 (completes); then a decode pass with all streams on id 1 — the first batch never returned. Pre-merge: 5/5 runs hung (4 probes + 1 same-day control from a worktree at the pre-merge tip).

**Symptoms:** no exception, no OOM message, SIGINT not delivered (main thread blocked in a C-level CUDA call), CPU spin ~150–170%; `faulthandler` stack ends in the device sync inside `BatchedHyps.add_results_` (`batched_beam_decoding_utils.py:417`); with `CUDA_LAUNCH_BLOCKING=1` or under `compute-sanitizer` the wedge did not occur — the failure needs asynchronous kernel execution. A `compute-sanitizer memcheck` run (full GPU 0) completed all passes with zero memory-access violations.

**Environment isolation (2026-12-11):** the pre-merge hang is **MIG-specific**. Pre-merge code (`b0c940c40`), identical repro, same neighbors at a flat ~6 requests/min throughout: full GPU 0 without sanitizer → **3/3 PASS** (~30 s per run, full trigger sequence); MIG devices 5 and 6 on GPU 7 → **2/2 HANG** (same signature; not partition-specific). No process shared our partitions (exclusive MIG tenancy). The remaining confound: MIG mode exists only on physical GPU 7 (where the neighbor Triton servers live), so "MIG context handling" vs "this physical GPU" cannot be fully separated without enabling MIG on a spare GPU. The likely mechanism is Triton kernel launch/context handling under MIG — the area upstream targeted with the `with torch.cuda.device(device):` launch guard, though removing that guard alone from merged code does not re-trigger the hang. Production runs on MIG, so the failing condition is the production condition: the repro gate must run on a MIG partition — a full-GPU gate cannot catch this bug.

**Resolution:** merging upstream `NVIDIA-NeMo/Speech` `main` into `key-term-bias-demo` removes the hang: pre-merge 5/5 runs hung (incl. a same-day control from a worktree at the pre-merge tip); post-merge 16/16 clean passes on the same MIG partition and script, including a 10-run release gate (all "NO HANG") and one run with the upstream launch-context guard removed (so the guard alone is not the fix; the responsible change among the 310 upstream commits is not isolated, and the timing-dependent character means a residual race cannot be fully excluded). The merged code also ships upstream's regression tests for both fixed bugs (`test_offsets_stay_non_negative_for_any_removal_position`, `test_triton_on_non_current_device`); the targeted biasing suite passes 34/34 on the merged tree. Track follow-up in SR-3760. Keep the repro script as a regression check for MIG deployments.

**Not a trigger (pre-merge, all clean):** a single registered trie (id 0) — the entire POC experiment above; `-1` ids — cases B and D, bit-identical transcripts; ids 0..7 simultaneously in one batch — the sticky-sessions benchmark; two tries registered sequentially with short decode passes in between.

**Historical context (pre-merge analysis):** the suspected mechanism was `ngram_multi_advance_triton_kernel` (`nemo/collections/asr/parts/submodules/ngram_lm/ngram_lm_triton.py`) walking a backoff chain with `while start_state_not_processed` and storing at unclamped `cur_ilabels` offsets, combined with the `add_model` padding gap (`num_arcs` copied vs `num_arcs_extended` advanced). The kernel is unchanged by the merge (upstream identical), so the observed fix comes from elsewhere in the merged decode path — consistent with a timing-sensitive race rather than a static out-of-bounds access. The pre-merge fork also carried an offset-shift underflow in `remove_model` (negative offsets for the removed slot); upstream's reworked `remove_model` (merged in) fixes that variant.

## Artifacts

- Benchmark: `scripts/asr_context_biasing/benchmark_per_stream_biasing_throughput.py`
- Hang repro: `scripts/asr_context_biasing/repro_multi_trie_beam_hang.py`
- Raw results and probe logs: `/mnt/md0/rja/tmp/opencode/ktb_poc/` (`results/ktb_poc_results.json`, `probe*.log`, `sanitizer.log`)
- Environment: poetry env `nemo-demo-mX8zF3Qi-py3.12` (repo nemo 3.1.0+0025c3213, torch 2.14.0+cu130), branch `key-term-bias-demo`
