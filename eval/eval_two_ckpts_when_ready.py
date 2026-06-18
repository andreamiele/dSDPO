#!/usr/bin/env python3
"""Single-command auto-launcher for a TWO-checkpoint fast_dllm eval in ONE 2-GPU job.

Gates on the LATER checkpoint (<ckpt_b>) being saved to node-local NVMe; by then the earlier
<ckpt_a> is already on disk too (save_total_limit keeps it). Submits ONE
eval_fastdllm_two_ckpts.sbatch job that sweeps BOTH checkpoints sequentially, so the eval
pipeline never exceeds 2 GPUs at once. Idempotent (single marker).

Usage:
  python3 eval_two_ckpts_when_ready.py <train_jobid> <run_name> <ckpt_a> <tag_a> <ckpt_b> <tag_b>

Detection runs ON the node via `srun --jobid=<train> --overlap` (node-local /nvmestore is not
visible from the login node), so this stays a single python3 invocation -> no compound-shell
permission prompts on cron fire. Prints one of:
    WAITING: checkpoint-<ckpt_b> not saved yet
    LAUNCHED jobid=<id>            (just submitted the combined eval)
    ALREADY SUBMITTED jobid=<id>   (combined eval already running/done)
    TRAIN GONE                     (training job ended; cannot probe node)
"""
import os
import subprocess
import sys

train_jobid, run_name = sys.argv[1], sys.argv[2]
ckpt_a, tag_a, ckpt_b, tag_b = sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
GATE_DIR = f"/nvmestore/mjazbec/dSDPO/checkpoints/{run_name}/checkpoint-{ckpt_b}"
SBATCH = "/home/mjazbec/dSDPO/slurm_scripts/eval_fastdllm_two_ckpts.sbatch"
MARKER = f"/home/mjazbec/dSDPO/.eval_{tag_a}_{tag_b}_submitted"  # on NFS/home (login-visible)


def sh(cmd, timeout=120):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return subprocess.CompletedProcess(cmd, 1, "", str(e))


if os.path.exists(MARKER):
    print("ALREADY SUBMITTED " + open(MARKER).read().strip())
    sys.exit(0)

q = sh(["squeue", "-j", train_jobid, "-h", "-o", "%T"]).stdout.strip()
if not q:
    print("TRAIN GONE")
    sys.exit(0)

probe = sh([
    "srun", "--jobid", train_jobid, "--overlap", "--time=00:01:00",
    "bash", "-lc", f"test -f {GATE_DIR}/adapter_model.safetensors && echo READY || echo NOPE",
], timeout=150)
if "READY" not in probe.stdout:
    print(f"WAITING: checkpoint-{ckpt_b} not saved yet")
    sys.exit(0)

res = sh(["sbatch", "--parsable",
          f"--export=ALL,RUN_NAME={run_name},CKPT_A={ckpt_a},TAG_A={tag_a},CKPT_B={ckpt_b},TAG_B={tag_b}",
          SBATCH])
jid = res.stdout.strip().split(";")[0]
if res.returncode == 0 and jid.isdigit():
    with open(MARKER, "w") as f:
        f.write(f"jobid={jid}")
    print(f"LAUNCHED jobid={jid}")
else:
    print(f"SUBMIT FAILED rc={res.returncode}: {res.stdout} {res.stderr}")
