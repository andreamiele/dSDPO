"""
One-time (re-runnable) cache builder for LiveCodeBench (release_v5), meant to run on the
scicore LOGIN node only:

- Compute nodes (a100/scicore/etc.) have no route to huggingface.co at all (DNS resolves, TCP
  connect times out -- confirmed via srun probe). Only the login node has internet.
- The login node caps each session at ~10GB RAM (systemd MemoryMax on the user slice). A plain
  non-streaming `load_dataset(...)` OOMs partway through Arrow-table generation, because some
  release_v5 problems carry very large decompressed private_test_cases blobs.

So this script uses `streaming=True` (never materializes the full 880-problem table) even
though it now keeps the FULL set: streaming still avoids ever holding the whole Arrow table in
memory at once, and the per-item MAX_RAW_BYTES/timeout guards below still apply so a handful of
pathological problems (huge or slow-to-decode private_test_cases blobs) are skipped rather than
OOMing the ~10GB-capped login-node session. Writes plain resolved JSON (test cases already
base64/zlib/pickle-decoded) to dataset/livecodebench_release_v5_subset.jsonl. That file is the
only thing eval/livecodebench.py reads at eval time -- compute nodes never need `datasets`'
livecodebench loading script or any network access for it.

Usage: run directly on the login node (needs HF_TOKEN / ~/.hf-token and outbound internet):
    python cache_livecodebench_subset.py
"""

import base64
import json
import os
import pickle
import signal
import time
import zlib

HF_TOKEN_PATH = os.path.expanduser("~/.hf-token")
HF_HOME = "/scicore/home/boguno0000/miele0000/dSDPO_artifacts/hf_cache"
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset", "livecodebench_release_v5_subset.jsonl")

MAX_RAW_BYTES = 150_000  # cheap pre-check on the *compressed* string, before decode/decompress
PER_ITEM_DECODE_TIMEOUT_S = 3  # guards against pathological high-compression-ratio blobs
# Targets raised above the full release_v5 test split size (~880) so nothing is left out by the
# old 90+60=150 cap -- the only problems now excluded are the ones that fail the MAX_RAW_BYTES /
# decode-timeout safety guards above (a handful of outsized blobs), not a deliberate subsample.
TARGET_STDIN = 1000
TARGET_FUNC = 1000
GIVE_UP_AFTER_SCANNED = 1000


class _Slow(Exception):
    pass


def _alarm(signum, frame):
    raise _Slow()


def _decode_private(raw):
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def _decode_with_timeout(raw, secs):
    signal.alarm(secs)
    try:
        return _decode_private(raw)
    finally:
        signal.alarm(0)


def main():
    with open(HF_TOKEN_PATH) as f:
        os.environ["HF_TOKEN"] = f.read().strip()
    os.environ["HF_HOME"] = HF_HOME

    from datasets import load_dataset

    signal.signal(signal.SIGALRM, _alarm)

    ds = load_dataset(
        "livecodebench/code_generation_lite", split="test", version_tag="release_v5",
        trust_remote_code=True, streaming=True,
    )

    stdin_items, func_items = [], []
    seen = skipped_size = skipped_decode = skipped_slow = 0
    t0 = time.time()
    for ex in ds:
        seen += 1
        if seen % 50 == 0:
            print(
                f"...scanned {seen}, kept {len(stdin_items)}+{len(func_items)}, "
                f"skipped(size={skipped_size},decode={skipped_decode},slow={skipped_slow}), {time.time()-t0:.1f}s",
                flush=True,
            )

        if len(ex["public_test_cases"]) > MAX_RAW_BYTES or len(ex["private_test_cases"]) > MAX_RAW_BYTES:
            skipped_size += 1
            continue

        try:
            public = json.loads(ex["public_test_cases"])
            private = _decode_with_timeout(ex["private_test_cases"], PER_ITEM_DECODE_TIMEOUT_S)
            metadata = json.loads(ex["metadata"])
        except _Slow:
            skipped_slow += 1
            continue
        except Exception:
            skipped_decode += 1
            continue

        record = {
            "question_title": ex["question_title"],
            "question_content": ex["question_content"],
            "platform": ex["platform"],
            "question_id": ex["question_id"],
            "contest_id": ex["contest_id"],
            "contest_date": ex["contest_date"],
            "starter_code": ex["starter_code"],
            "difficulty": ex["difficulty"],
            "public_test_cases": public,
            "private_test_cases": private,
            "fn_name": metadata.get("func_name"),
        }
        is_functional = bool(ex["starter_code"] and ex["starter_code"].strip())
        if is_functional and len(func_items) < TARGET_FUNC:
            func_items.append(record)
        elif not is_functional and len(stdin_items) < TARGET_STDIN:
            stdin_items.append(record)

        if len(stdin_items) >= TARGET_STDIN and len(func_items) >= TARGET_FUNC:
            break
        if seen > GIVE_UP_AFTER_SCANNED:
            print(f"giving up after {GIVE_UP_AFTER_SCANNED} scanned, taking what we have", flush=True)
            break

    print(
        f"scanned {seen} (skipped_size={skipped_size} skipped_decode={skipped_decode} "
        f"skipped_slow={skipped_slow}); kept {len(stdin_items)} stdin + {len(func_items)} functional, "
        f"total time {time.time()-t0:.1f}s"
    )

    with open(OUT_PATH, "w") as f:
        for r in stdin_items + func_items:
            f.write(json.dumps(r) + "\n")
    print("wrote", OUT_PATH)


if __name__ == "__main__":
    main()
