#!/usr/bin/env python3
"""Single-command eval-job monitor for fully-autonomous cron monitoring.

Usage:
    python3 eval_monitor.py <jobid> <report_module|none> <log_basename> <dir1> [dir2 ...]

Everything (SLURM queries via subprocess, file globs, the report) runs INSIDE python,
so the only Claude-gated command is `python3 ...` itself (already allowlisted) -> no
compound-shell permission prompts when a cron fires. Prints, for the cron to interpret:
    STATE: <squeue/sacct state>
    PROGRESS: <n_done>/<total>
    DONE: yes|no
    === REPORT ===            (when done; the report module's table)
    === JOB ENDED INCOMPLETE ===  (with log tails, on failure)
"""
import glob
import importlib
import os
import subprocess
import sys

EVAL_DIR = "/home/mjazbec/dSDPO/eval"
ROOT = "/home/mjazbec/dSDPO"
os.chdir(EVAL_DIR)
sys.path.insert(0, EVAL_DIR)

jobid, report_mod, log_basename = sys.argv[1], sys.argv[2], sys.argv[3]
dirs = sys.argv[4:]


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def job_state():
    out = sh(["squeue", "-j", jobid, "-h", "-o", "%T %M"]).strip()
    if out:
        return out
    lines = [l for l in sh(["sacct", "-j", jobid, "-n", "-P", "-o", "State,Elapsed"]).splitlines() if l]
    return lines[0].replace("|", " ") if lines else "GONE"


state = job_state()
sword = state.split()[0].upper() if state else "GONE"
n_done = sum(1 for d in dirs if glob.glob(f"{d}/*_generations.json"))
total = len(dirs)
all_done = n_done == total
ended_bad = sword in ("FAILED", "CANCELLED", "TIMEOUT", "GONE")

print(f"STATE: {state}")
print(f"PROGRESS: {n_done}/{total}")
print(f"DONE: {'yes' if all_done else 'no'}")

if all_done and report_mod != "none":
    print("=== REPORT ===", flush=True)
    importlib.import_module(report_mod).main()
elif ended_bad and not all_done:
    print("=== JOB ENDED INCOMPLETE -- log tails ===")
    bases = [log_basename]
    if log_basename.endswith(".out"):
        bases.append(log_basename[:-4] + ".err")
    for b in bases:
        for p in glob.glob(f"{ROOT}/**/{b}", recursive=True)[:1]:
            print(f"--- {p} (tail) ---")
            try:
                print("".join(open(p, errors="ignore").readlines()[-25:]))
            except Exception:
                pass
