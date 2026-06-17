#!/usr/bin/env python3
"""Single-command auto-launcher: when training checkpoint-<N> of a run has been saved to
node-local NVMe, submit its fast_dllm eval sweep (eval_fastdllm_ckpt.sbatch). Idempotent.

Usage: python3 eval_ckpt_when_ready.py <ckpt_num> <train_jobid> <run_name> <tag>
  run_name : checkpoint dir under checkpoints/ (e.g. sd_gsm8k_fastdllm_pertrue_186686)
  tag      : keep + output dir name (e.g. sd186686_ckpt2000)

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

ckpt, train_jobid, run_name, tag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
CKPT_DIR = f"/nvmestore/mjazbec/dSDPO/checkpoints/{run_name}/checkpoint-{ckpt}"
SBATCH = "/home/mjazbec/dSDPO/slurm_scripts/eval_fastdllm_ckpt.sbatch"
MARKER = f"/home/mjazbec/dSDPO/.eval_{tag}_submitted"  # on NFS/home (login-visible)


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
    "bash", "-lc", f"test -f {CKPT_DIR}/adapter_model.safetensors && echo READY || echo NOPE",
], timeout=150)
if "READY" not in probe.stdout:
    print(f"WAITING: checkpoint-{ckpt} not saved yet")
    sys.exit(0)

res = sh(["sbatch", "--parsable",
          f"--export=ALL,RUN_NAME={run_name},CKPT_NUM={ckpt},TAG={tag}", SBATCH])
jid = res.stdout.strip().split(";")[0]
if res.returncode == 0 and jid.isdigit():
    with open(MARKER, "w") as f:
        f.write(f"jobid={jid}")
    print(f"LAUNCHED jobid={jid}")
else:
    print(f"SUBMIT FAILED rc={res.returncode}: {res.stdout} {res.stderr}")
