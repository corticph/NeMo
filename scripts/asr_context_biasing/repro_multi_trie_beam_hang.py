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
Reproduce the multi-trie beam-decode hang in GPUBiasingMultiModel.

Sequence (deterministic hang observed with nemo 3.1.0+0025c3213, torch 2.14.0+cu130,
parakeet-tdt-0.6b-v2, MIG 1g.10gb):

  1. Build a BeamBatchedTDTInfer (malsd_batch) with enable_per_stream_biasing=True.
  2. Register the SAME compiled trie three times into its GPUBiasingMultiModel
     (model ids 0, 1, 2) BEFORE any decode.
  3. Decode all batches with every stream mapped to model id 0  -> completes.
  4. Decode the same batches with every stream mapped to model id 1
     -> the first batch never returns: CPU spins (~170%), GPU goes idle,
     no error, no OOM, SIGINT is not delivered (the main thread is inside a
     C-level call).

Not-a-trigger (probe_hang.py): registering ids 0 and 1 sequentially and decoding
only 2 batches - decoding with id 1 then completes. The sticky-sessions
benchmark also decoded ids 0..7 simultaneously in one batch without hanging.
The trigger seems to require: multiple tries registered up-front, a full
decode pass on id 0, and then a decode pass that switches to id 1.

A faulthandler watchdog dumps the Python stack while the hang develops.

Usage:

CUDA_VISIBLE_DEVICES=MIG-<uuid> HF_HUB_OFFLINE=1 python repro_multi_trie_beam_hang.py \\
    --manifest /path/to/manifest.json --key-terms /path/to/key_terms.txt
"""

import argparse
import faulthandler
import json

import numpy as np
import soundfile as sf
import torch
import torchaudio

from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import (
    BoostingTreeModelConfig,
    GPUBoostingTreeModel,
)
from nemo.collections.asr.parts.submodules.tdt_beam_decoding import BeamBatchedTDTInfer

MODEL = "nvidia/parakeet-tdt-0.6b-v2"
DEFAULT_MANIFEST = "/mnt/md0/rja/tmp/opencode/radai_bias_full/manifest.json"
DEFAULT_KEYTERMS = "/mnt/md0/rja/tmp/opencode/radai_bias_full/key_terms.txt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    p.add_argument("--key-terms", type=str, default=DEFAULT_KEYTERMS)
    p.add_argument("--model", type=str, default=MODEL)
    p.add_argument("--n-utterances", type=int, default=64)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--watchdog-s", type=int, default=240, help="faulthandler dump interval")
    return p.parse_args()


def load_batches(manifest, n, seed, batch_size, device):
    recs = [json.loads(l) for l in open(manifest) if l.strip()]
    idx = np.random.RandomState(seed).permutation(len(recs))[:n]
    wavs = []
    for i in idx:
        data, sr = sf.read(recs[i]["audio_filepath"], dtype="float32")
        t = torch.from_numpy(data)
        if t.dim() > 1:
            t = t.mean(dim=1)
        if sr != 16000:
            t = torchaudio.functional.resample(t, sr, 16000)
        wavs.append(t)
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


def main():
    args = parse_args()
    faulthandler.dump_traceback_later(args.watchdog_s, repeat=60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    terms = sorted({l.strip() for l in open(args.key_terms) if l.strip()})
    batches = load_batches(args.manifest, args.n_utterances, args.seed, args.batch_size, device)
    print(f"{len(batches)} batches of {args.batch_size} | {len(terms)} key terms", flush=True)

    model = ASRModel.from_pretrained(model_name=args.model, map_location=device)
    model.eval()
    model.to(dtype=torch.bfloat16)
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    tokenizer = model.tokenizer
    durations = list(model.to_config_dict()["model_defaults"]["tdt_durations"])

    trie = GPUBoostingTreeModel.from_config(
        BoostingTreeModelConfig(
            key_phrases_list=terms, context_score=1.0, depth_scaling=2.0, bpe_mode="case_insensitive"
        ),
        tokenizer=tokenizer,
    )

    infer = BeamBatchedTDTInfer(
        decoder_model=model.decoder,
        joint_model=model.joint,
        durations=durations,
        blank_index=tokenizer.vocab_size,
        beam_size=args.beam_size,
        score_norm=True,
        return_best_hypothesis=True,
        allow_cuda_graphs=False,
        enable_per_stream_biasing=True,
    )
    mm = infer.decoding_computer.biasing_multi_model
    mm.to(device)

    with torch.inference_mode():
        encoded = [model(input_signal=a, input_signal_length=l) for a, l in batches]

    # three tries registered up-front, before any decode
    mids = {alpha: mm.add_model(model=trie, alpha=alpha) for alpha in [0.5, 2.0, 4.0]}
    print(f"registered model ids: {mids}", flush=True)

    for alpha, mid in mids.items():
        print(f"decode pass with model id {mid} (alpha {alpha})", flush=True)
        for bi, (enc, enc_len) in enumerate(encoded):
            ids = torch.full([enc.shape[0]], fill_value=mid, dtype=torch.long, device=device)
            print(f"  batch {bi} start", flush=True)
            with torch.inference_mode():
                infer(encoder_output=enc, encoded_lengths=enc_len, multi_biasing_ids=ids)
        torch.cuda.synchronize()
        print(f"  pass done", flush=True)
    print("NO HANG", flush=True)


if __name__ == "__main__":
    main()
