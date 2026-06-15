#!/usr/bin/env python3
"""Verify fast_dllm decoding + NFE tracking are correct under batch_size > 1.

Two checks on the base LLaDA-8B-Instruct (the decoding logic is what's under test):
  (A) REPLICATE: run one prompt replicated 8x as a bs=8 batch (all equal length,
      no padding). All 8 rows must give IDENTICAL NFE and output, and match bs=1.
      -> isolates the fast_dllm unmask + NFE logic from any padding effect.
  (B) DISTINCT: 8 different prompts at bs=8 (left-padded) vs each at bs=1 (no pad).
      -> measures any real-world batch effect from left-padding + no attention mask
         (a property of the existing eval, shared by all strategies).
"""
import sys
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "/home/mjazbec/dSDPO/eval")
from generation_unified import generate_unified
from gsm8k import GSM8KDataset

MODEL = "GSAI-ML/LLaDA-8B-Instruct"
THR, GEN_L, BLK = 0.9, 256, 32
dev = "cuda"

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16).to(dev).eval()
ds = GSM8KDataset(tok, subsample=8, num_examples=0, add_reasoning=True)


def run(ids):
    r = generate_unified(model, ids.to(dev), remasking="fast_dllm", thres=THR,
                         gen_length=GEN_L, block_length=BLK, temperature=0.0)
    return r.sequences[:, -GEN_L:].cpu(), r.steps_taken.cpu().tolist()


# ---- (A) REPLICATE: one prompt x8, all identical length ----
one = ds.collate_fn([ds[0]])["input_ids"]              # (1, P)
rep8 = one.repeat(8, 1)                                  # (8, P) identical rows, no padding
g_rep, nfe_rep = run(rep8)
g_one, nfe_one = run(one)
rows_identical = all(torch.equal(g_rep[i], g_rep[0]) for i in range(8)) and len(set(nfe_rep)) == 1
matches_bs1 = torch.equal(g_rep[0], g_one[0]) and nfe_rep[0] == nfe_one[0]
print("=== (A) REPLICATE (isolates fast_dllm batch logic) ===")
print(f"  bs=8 rows all identical NFE+output : {rows_identical}  (nfe_rep={nfe_rep})")
print(f"  bs=8 row0 == bs=1                  : {matches_bs1}  (nfe bs1={nfe_one[0]})")
print(f"  --> {'PASS' if rows_identical and matches_bs1 else 'FAIL'}: unmask + NFE are batch-size-independent")

# ---- (B) DISTINCT: 8 different prompts, bs=8 vs bs=1 ----
batch8 = ds.collate_fn([ds[i] for i in range(8)])["input_ids"]   # (8, P) left-padded
g8, nfe8 = run(batch8)
nfe1, out_match = [], []
for i in range(8):
    ids1 = ds.collate_fn([ds[i]])["input_ids"]
    g1, n1 = run(ids1)
    nfe1.append(n1[0])
    out_match.append(torch.equal(g8[i], g1[0]))
print("=== (B) DISTINCT prompts: bs=8 (padded) vs bs=1 (no pad) ===")
print(f"  per-example NFE bs=8 : {nfe8}")
print(f"  per-example NFE bs=1 : {nfe1}")
print(f"  NFE identical        : {nfe8 == nfe1}")
print(f"  outputs identical    : {all(out_match)} ({sum(out_match)}/8)")
print("  (any mismatch here = left-padding/attn-mask effect, shared with the existing low_confidence eval,")
print("   NOT a fast_dllm bug; identical => model is robust to the left-padding too)")
print("BATCH CONSISTENCY TEST DONE")
