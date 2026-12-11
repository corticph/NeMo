# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
POC benchmark: throughput cost of enabling per-stream key-term biasing (ktb) on TDT decoding.

Cases (per decode mode):
  A  off        : enable_per_stream_biasing=False, no biasing multi-model
  B  on_no_trie : feature enabled, zero tries registered, all stream ids -1
                  (the "feature on, request without key terms" case)
  C  on_trie    : feature enabled, one trie registered, all streams mapped to it
  D  on_mixed   : feature enabled, half of each batch mapped to the trie, half -1

Decode modes: greedy_batch (GreedyBatchedTDTInfer) and malsd_batch beam search
(BeamBatchedTDTInfer). Decode-only timing on pre-encoded audio (the encoder is
timed separately; it is case-independent). CUDA graphs are disabled to match
scripts/benchmark_sticky_sessions.py, so absolute RTFx is not comparable to
benchmark_decoding_throughput.csv (which allows CUDA graphs).

Correctness checks: case B must produce transcripts identical to case A (the
biasing code must not change output when no trie is registered); in case D only
streams mapped to the trie may change transcripts.

Usage:

CUDA_VISIBLE_DEVICES=MIG-<uuid> HF_HUB_OFFLINE=1 python benchmark_per_stream_biasing_throughput.py \\
    --manifest /path/to/manifest.json --key-terms /path/to/key_terms.txt \\
    --n-utterances 500 --batch-size 8 --beam-size 4 --out ./results
"""

import argparse
import json
import os
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio

from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import (
    BoostingTreeModelConfig,
    GPUBoostingTreeModel,
)
from nemo.collections.asr.parts.submodules.rnnt_greedy_decoding import GreedyBatchedTDTInfer
from nemo.collections.asr.parts.submodules.tdt_beam_decoding import BeamBatchedTDTInfer
from nemo.collections.asr.parts.utils import rnnt_utils
from nemo.utils import logging

MODEL = "nvidia/parakeet-tdt-0.6b-v2"
# Defaults point at the prepared MedRad data produced by eval_keyterm_biasing_radai.py
DEFAULT_MANIFEST = "/mnt/md0/rja/tmp/opencode/radai_bias_full/manifest.json"
DEFAULT_KEYTERMS = "/mnt/md0/rja/tmp/opencode/radai_bias_full/key_terms.txt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    p.add_argument("--key-terms", type=str, default=DEFAULT_KEYTERMS)
    p.add_argument("--model", type=str, default=MODEL)
    p.add_argument("--n-utterances", type=int, default=500)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--out", type=str, default="./results")
    return p.parse_args()


def load_subset(manifest, n, seed):
    recs = [json.loads(l) for l in open(manifest) if l.strip()]
    idx = np.random.RandomState(seed).permutation(len(recs))[:n]
    return [recs[i] for i in idx]


def read_audio(recs):
    wavs = []
    for r in recs:
        data, sr = sf.read(r["audio_filepath"], dtype="float32")
        t = torch.from_numpy(data)
        if t.dim() > 1:
            t = t.mean(dim=1)
        if sr != 16000:
            t = torchaudio.functional.resample(t, sr, 16000)
        wavs.append(t)
    return wavs


def make_batches(wavs, batch_size, device):
    batches = []
    for i in range(0, len(wavs), batch_size):
        chunk = wavs[i : i + batch_size]
        maxlen = max(w.shape[0] for w in chunk)
        batch = torch.zeros(len(chunk), maxlen, dtype=torch.float32, device=device)
        lengths = torch.zeros(len(chunk), dtype=torch.long, device=device)
        for j, w in enumerate(chunk):
            batch[j, : w.shape[0]] = w
            lengths[j] = w.shape[0]
        batches.append((batch, lengths))
    return batches


def sync_time(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, out


def ids_for_case(case, model_id, batch_size, device):
    if case == "A":
        return None
    ids = torch.full([batch_size], fill_value=-1, dtype=torch.long, device=device)
    if case == "C":
        ids.fill_(model_id)
    elif case == "D":
        ids[: batch_size // 2] = model_id
    return ids


def greedy_call(infer, encoded, encoded_len, ids):
    # direct computer call; x layout [B, T, D] as in GreedyBatchedTDTInfer.forward
    with torch.inference_mode():
        x = encoded.transpose(1, 2)
        batched_hyps, _ = infer.decoding_computer(
            x=x, out_len=encoded_len, prev_batched_state=None, multi_biasing_ids=ids
        )
        hyps = rnnt_utils.batched_hyps_to_hypotheses(batched_hyps, batch_size=x.shape[0])
    return [h.y_sequence.tolist() if not isinstance(h.y_sequence, list) else h.y_sequence for h in hyps]


def make_beam_call(tokenizer):
    def beam_call(infer, encoded, encoded_len, ids):
        with torch.inference_mode():
            hyps = infer(encoder_output=encoded, encoded_lengths=encoded_len, multi_biasing_ids=ids)[0]
        return [h.text if h.text is not None else tokenizer.ids_to_text(h.y_sequence.tolist()) for h in hyps]

    return beam_call


def run_case(name, mode, case, model_id, infer, call_fn, batches, args, encode_times, asr_model):
    device = batches[0][0].device
    decode_times = [0.0] * args.repeats
    texts = None
    torch.cuda.reset_peak_memory_stats()
    for bi, (audio, alens) in enumerate(batches):
        enc_s, (encoded, encoded_len) = sync_time(lambda: asr_model(input_signal=audio, input_signal_length=alens))
        if case == "A":
            encode_times.setdefault(mode, []).append(enc_s)
        ids = ids_for_case(case, model_id, audio.shape[0], device)
        for rep in range(-args.warmup, args.repeats):
            dt, out = sync_time(lambda: call_fn(infer, encoded, encoded_len, ids))
            if rep >= 0:
                decode_times[rep] += dt
            if rep == args.repeats - 1:
                texts = out if texts is None else texts + out
    peak_mem = torch.cuda.max_memory_allocated() / 1024**3
    return {
        "case": case,
        "name": name,
        "mode": mode,
        "decode_s": decode_times,
        "decode_s_mean": float(np.mean(decode_times)),
        "decode_s_std": float(np.std(decode_times)),
        "peak_mem_gb": peak_mem,
        "texts": texts,
    }


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    logging.info(f"Device: {device}")

    recs = load_subset(args.manifest, args.n_utterances, args.seed)
    wavs = read_audio(recs)
    total_audio = sum(w.shape[0] for w in wavs) / 16000.0
    batches = make_batches(wavs, args.batch_size, device)
    terms = sorted({l.strip() for l in open(args.key_terms) if l.strip()})
    logging.info(
        f"Utterances: {len(wavs)} | audio {total_audio/3600:.3f} h | batches {len(batches)} | terms {len(terms)}"
    )

    model = ASRModel.from_pretrained(model_name=args.model, map_location=device)
    model.eval()
    model.to(dtype=torch.bfloat16)
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    tokenizer = model.tokenizer
    durations = list(model.to_config_dict()["model_defaults"]["tdt_durations"])
    vocab_size = tokenizer.vocab_size

    # compile trie once (timed)
    trie_cfg = BoostingTreeModelConfig(
        key_phrases_list=terms, context_score=1.0, depth_scaling=2.0, bpe_mode="case_insensitive"
    )
    t0 = time.perf_counter()
    trie = GPUBoostingTreeModel.from_config(trie_cfg, tokenizer=tokenizer)
    torch.cuda.synchronize()
    compile_s = time.perf_counter() - t0
    logging.info(f"Trie compiled in {compile_s:.2f}s | states {trie.num_states} | arcs {trie.num_arcs}")

    beam_args = dict(beam_size=args.beam_size, score_norm=True, return_best_hypothesis=True, allow_cuda_graphs=False)

    # one plain infer + one per-stream infer per mode (each per-stream infer owns its multi-model)
    greedy_off = GreedyBatchedTDTInfer(
        decoder_model=model.decoder,
        joint_model=model.joint,
        blank_index=vocab_size,
        durations=durations,
        use_cuda_graph_decoder=False,
    )
    greedy_ktb = GreedyBatchedTDTInfer(
        decoder_model=model.decoder,
        joint_model=model.joint,
        blank_index=vocab_size,
        durations=durations,
        use_cuda_graph_decoder=False,
        enable_per_stream_biasing=True,
    )
    greedy_mm = greedy_ktb.decoding_computer.biasing_multi_model
    greedy_mm.to(device)

    beam_off = BeamBatchedTDTInfer(
        decoder_model=model.decoder,
        joint_model=model.joint,
        durations=durations,
        blank_index=vocab_size,
        **beam_args,
        enable_per_stream_biasing=False,
    )
    beam_ktb = BeamBatchedTDTInfer(
        decoder_model=model.decoder,
        joint_model=model.joint,
        durations=durations,
        blank_index=vocab_size,
        **beam_args,
        enable_per_stream_biasing=True,
    )
    beam_mm = beam_ktb.decoding_computer.biasing_multi_model
    beam_mm.to(device)

    t0 = time.perf_counter()
    greedy_model_id = greedy_mm.add_model(model=trie, alpha=args.alpha)
    beam_model_id = beam_mm.add_model(model=trie, alpha=args.alpha)
    torch.cuda.synchronize()
    register_s = time.perf_counter() - t0
    logging.info(f"Trie registered into both multi-models in {register_s:.3f}s")

    encode_times = {}
    # untimed encoder warmup over all batches (cuDNN autotune, allocations)
    with torch.inference_mode():
        for audio, alens in batches:
            model(input_signal=audio, input_signal_length=alens)
    torch.cuda.synchronize()
    results = []
    for mode, infer_pairs in [
        ("greedy", [("A", greedy_off), ("B", greedy_ktb), ("C", greedy_ktb), ("D", greedy_ktb)]),
        ("beam4", [("A", beam_off), ("B", beam_ktb), ("C", beam_ktb), ("D", beam_ktb)]),
    ]:
        call_fn = greedy_call if mode == "greedy" else make_beam_call(tokenizer)
        model_id = greedy_model_id if mode == "greedy" else beam_model_id
        for case, infer in infer_pairs:
            logging.info(f"Running mode={mode} case={case}")
            results.append(
                run_case(
                    name=f"{mode}_{case}",
                    mode=mode,
                    case=case,
                    model_id=model_id,
                    infer=infer,
                    call_fn=call_fn,
                    batches=batches,
                    args=args,
                    encode_times=encode_times,
                    asr_model=model,
                )
            )

    # correctness checks; mapped mask follows actual per-batch sizes
    batch_sizes = [b.shape[0] for b, _ in batches]
    mapped = [i < bs // 2 for bs in batch_sizes for i in range(bs)]
    texts = {r["name"]: r["texts"] for r in results}
    checks = {}
    for mode in ["greedy", "beam4"]:
        a, b, c, d = (texts[f"{mode}_{x}"] for x in "ABCD")
        eq_b = sum(1 for x, y in zip(a, b) if x == y)
        chg_c = sum(1 for x, y in zip(a, c) if x != y)
        chg_d_mapped = sum(1 for bi in range(len(d)) if mapped[bi] and a[bi] != d[bi])
        chg_d_unmapped = sum(1 for bi in range(len(d)) if not mapped[bi] and a[bi] != d[bi])
        checks[mode] = {
            "B_equals_A": f"{eq_b}/{len(a)}",
            "C_changed_vs_A": f"{chg_c}/{len(a)}",
            "D_changed_mapped": f"{chg_d_mapped}/{sum(mapped)}",
            "D_changed_unmapped": f"{chg_d_unmapped}/{len(mapped) - sum(mapped)}",
        }

    # report
    enc_s = {m: float(np.sum(v)) for m, v in encode_times.items()}
    report = {
        "meta": vars(args)
        | {
            "device": str(device),
            "total_audio_s": total_audio,
            "n_terms": len(terms),
            "trie_states": int(trie.num_states),
            "trie_arcs": int(trie.num_arcs),
            "trie_compile_s": compile_s,
            "trie_register_s": register_s,
            "encode_s": enc_s,
            "dtype": "bfloat16",
            "cuda_graphs": False,
        },
        "checks": checks,
        "results": [],
    }

    print("\n" + "=" * 110)
    print(
        f"ktb throughput POC | {args.model} | audio {total_audio/3600:.3f} h"
        f" | batch {args.batch_size} | bf16 | no CUDA graphs"
    )
    print("=" * 110)
    print(
        f"{'case':<16} {'decode s':>16} {'RTFx dec':>9} {'RTFx full':>10} {'drop dec':>9} {'drop full':>10} {'peak GB':>8}"
    )
    base = {}
    for r in results:
        rtfx_dec = total_audio / r["decode_s_mean"]
        e = enc_s[r["mode"]]
        rtfx_full = total_audio / (r["decode_s_mean"] + e)
        if r["case"] == "A":
            base[r["mode"]] = (rtfx_dec, rtfx_full)
        bd, bf = base[r["mode"]]
        drop_dec = 100.0 * (1.0 - rtfx_dec / bd)
        drop_full = 100.0 * (1.0 - rtfx_full / bf)
        label = f"{r['mode']}/{r['case']}"
        print(
            f"{label:<16} {r['decode_s_mean']:>10.3f}±{r['decode_s_std']:.3f} {rtfx_dec:>9.1f} {rtfx_full:>10.1f}"
            f" {drop_dec:>8.2f}% {drop_full:>9.2f}% {r['peak_mem_gb']:>8.2f}"
        )
        report["results"].append(
            r
            | {
                "rtfx_decode": rtfx_dec,
                "rtfx_full": rtfx_full,
                "drop_pct_decode": drop_dec,
                "drop_pct_full": drop_full,
            }
        )
        r.pop("texts", None)

    print("\nCorrectness checks (transcripts):")
    for mode, c in checks.items():
        print(
            f"  {mode}: B==A {c['B_equals_A']} | C changed {c['C_changed_vs_A']}"
            f" | D changed mapped {c['D_changed_mapped']} unmapped {c['D_changed_unmapped']}"
        )
    print(f"\nEncode pass: {enc_s} | trie compile {compile_s:.2f}s | register {register_s:.3f}s")

    with open(os.path.join(args.out, "ktb_poc_results.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    logging.info(f"Saved {os.path.join(args.out, 'ktb_poc_results.json')}")


if __name__ == "__main__":
    main()
