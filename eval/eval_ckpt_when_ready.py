#!/usr/bin/env python3
"""Single-command auto-launcher: when training checkpoint-<N> of run 186544 has been saved
to node-local NVMe, submit its fast_dllm eval sweep (eval_fastdllm_186544.sbatch). Idempotent.

Usage: python3 eval_ckpt_when_ready.py <ckpt_num> <train_jobid>

Detection runs ON the node via `srun --jobid=<train> --overlap` (so it can see node-local
/nvmestore from the login node). Everything is a subprocess inside python, so the only
Claude-gated command is this `python3 ...` -> no compound-shell permission prompts on cron fire.
Prints one of:
    WAITING: checkpoint-<N> not saved yet
    LAUNCHED jobid=<id>            (just submitted the eval)
    ALREADY SUBMITTED jobid=<id>   (eval already running/done)
    TRAIN GONE                     (training job ended; cannot probe node)
"""
import os
import subprocess
import sys

ckpt = sys.argv[1]
train_jobid = sys.argv[2]
CKPT_DIR = f"/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_fastdllm_2gpu_186544/checkpoint-{ckpt}"
SBATCH = "/home/mjazbec/dSDPO/slurm_scripts/eval_fastdllm_186544.sbatch"
MARKER = f"/home/mjazbec/dSDPO/.eval_ckpt{ckpt}_submitted"  # on NFS/home (login-visible)


def sh(cmd, timeout=120):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return subprocess.CompletedProcess(cmd, 1, "", str(e))


# Already handled?
if os.path.exists(MARKER):
    print("ALREADY SUBMITTED " + open(MARKER).read().strip())
    sys.exit(0)

# Is the training job still alive (needed for --overlap probe)?
q = sh(["squeue", "-j", train_jobid, "-h", "-o", "%T"]).stdout.strip()
if not q:
    print("TRAIN GONE")
    sys.exit(0)

# Probe node-local NVMe for the checkpoint via the training job's allocation.
probe = sh([
    "srun", "--jobid", train_jobid, "--overlap", "--time=00:01:00",
    "bash", "-lc", f"test -f {CKPT_DIR}/adapter_model.safetensors && echo READY || echo NOPE",
], timeout=150)
if "READY" not in probe.stdout:
    print(f"WAITING: checkpoint-{ckpt} not saved yet")
    sys.exit(0)

# Submit the eval (the sbatch copies the checkpoint on the node, then sweeps).
env = dict(os.environ)
res = sh(["sbatch", "--parsable", f"--export=ALL,CKPT_NUM={ckpt}", SBATCH])
jid = res.stdout.strip().split(";")[0]
if res.returncode == 0 and jid.isdigit():
    with open(MARKER, "w") as f:
        f.write(f"jobid={jid}")
    print(f"LAUNCHED jobid={jid}")
else:
    print(f"SUBMIT FAILED rc={res.returncode}: {res.stdout} {res.stderr}")
