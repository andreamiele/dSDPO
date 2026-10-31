# dSDPO — exploration branch (`fast-dllm-xu-explore`)

Trimmed copy of `fast-dllm-xu-dev`: only the self-distillation training code, the eval
pipeline, and the configs behind the final paper results. Full experiment history, ablations,
notebooks and plots live on `fast-dllm-xu-dev`.

## Environment

```bash
conda env create -f env.yml
conda activate d1
```

## Layout

- `diffu-grpo/` — training
  - `self_distill_trainer.py`, `self_distill_train.py` — trajectory-internal self-distillation
  - `run_self_distill.sh` — launcher (`CONFIG`, `DATASET`, `NUM_ITER` via env)
  - `slurm_scripts/` — final-result configs and their launchers
- `eval/` — `eval.py` (generation), `parse_and_get_acc.py` / `parser_json.py` (scoring),
  `run_*_eval.sh` per final run
- `slurm_scripts/` — scicore eval sbatch wrappers for the final runs
- `dataset/` — Countdown / Sudoku test sets

## Final-result configs (`diffu-grpo/slurm_scripts/`)

| run | config | launcher |
|---|---|---|
| LLaDA GSM8K L256 | `self_distill_fastdllm_L256_lengrade.yaml` | `CONFIG=... DATASET=gsm8k bash run_self_distill.sh` |
| LLaDA MATH L256 | `self_distill_fastdllm_L256_math_onpolicy_lengrade_target180.yaml` | `dsdpo_fast_sd_math_onpolicy_lengrade_target180_L256.sbatch` (NUM_ITER=1) |
| LLaDA code L256 | `self_distill_fastdllm_L256_code_lengrade_target160.yaml` | `dsdpo_fast_sd_code_lengrade_target160_L256.sbatch` |
| LLaDA code L256, no length grading (LCB) | `self_distill_fastdllm_L256_code.yaml` | `dsdpo_fast_sd_code_L256.sbatch` |
| ESPO Countdown L128 / L256 | `self_distill_fastdllm_countdown_espo_L128.yaml` / `_L256.yaml` | `dsdpo_fast_sd_countdown_espo_L128.sbatch` / `_L256.sbatch` |
| ESPO code L256 | `self_distill_fastdllm_code_espo_L256_lengrade_target160.yaml` | `dsdpo_fast_sd_code_espo_L256_lengrade_target160.sbatch` |
| GDSD Countdown L128 / L256 | `self_distill_fastdllm_countdown_gdsd.yaml` / `_L256.yaml` | `self_distill_fastdllm_countdown_gdsd_local.sh` / `_L256_local.sh` |

ESPO runs need the merged ESPO base (`merge_espo_countdown.sbatch`, `merge_lora_checkpoint.py`).
