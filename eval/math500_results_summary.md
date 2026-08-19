# MATH-500 — all fast_dllm eval results in this checkout

Auto-generated from `eval/eval_results/fastdllm_math/*/thr*/` using the same scoring logic as `eval/plots_math500_l512_lengrade.ipynb` (`parse_math_answers` / `is_equiv` for accuracy, mean `nfe` field for NFE, `count_effective_tokens` for effective length). Regenerate with `collect_math500_results.py` any time new eval results land.

**`complete` = false** means the threshold dir has fewer than 500 generations (a rank shard crashed/never ran) — per project memory, the two eval shards are NOT equally hard (fixed index split, not random), so an incomplete row's accuracy is not a reliable estimate and should be re-run before trusting it.


## base_L512_probe

### `base_L512_probe`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `[]`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 33.4 | 88.94 | 403.95 | 500/500 | yes |
| 0.7 | 36.4 | 105.62 | 404.2 | 500/500 | yes |
| 0.8 | 37.8 | 127.23 | 403.8 | 500/500 | yes |
| 0.9 | 40.0 | 156.26 | 403.79 | 500/500 | yes |
| 0.95 | 41.4 | 182.25 | 403.88 | 500/500 | yes |
| 0.99 | 41.0 | 235.95 | 403.41 | 500/500 | yes |


## dparallel_L128

### `dparallel_L128`

- model_path: `['Zigeng/dParallel-LLaDA-8B-instruct']`
- checkpoint_path: `[]`
- gen_length: [128]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 16.4 | 17.16 | 81.15 | 500/500 | yes |
| 0.7 | 19.0 | 20.07 | 86.2 | 500/500 | yes |
| 0.8 | 21.0 | 23.85 | 88.6 | 500/500 | yes |
| 0.9 | 22.6 | 30.44 | 90.3 | 500/500 | yes |
| 0.95 | 26.6 | 37.69 | 91.28 | 500/500 | yes |
| 0.99 | 24.8 | 53.65 | 90.13 | 500/500 | yes |


## dparallel_L256

### `dparallel_L256`

- model_path: `['Zigeng/dParallel-LLaDA-8B-instruct']`
- checkpoint_path: `[]`
- gen_length: [256]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 13.8 | 27.14 | 153.14 | 500/500 | yes |
| 0.7 | 18.4 | 30.84 | 160.13 | 500/500 | yes |
| 0.8 | 26.0 | 36.3 | 165.09 | 500/500 | yes |
| 0.9 | 31.2 | 45.26 | 167.93 | 500/500 | yes |
| 0.95 | 29.6 | 55.6 | 172.33 | 500/500 | yes |
| 0.99 | 32.4 | 79.18 | 167.14 | 500/500 | yes |


## dparallel_L512

### `dparallel_L512`

- model_path: `['Zigeng/dParallel-LLaDA-8B-instruct']`
- checkpoint_path: `[]`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 19.0 | 43.35 | 288.32 | 500/500 | yes |
| 0.7 | 22.0 | 49.05 | 301.25 | 500/500 | yes |
| 0.8 | 31.4 | 55.99 | 307.03 | 500/500 | yes |
| 0.9 | 35.4 | 67.79 | 310.02 | 500/500 | yes |
| 0.95 | 39.8 | 82.44 | 313.19 | 500/500 | yes |
| 0.99 | 41.4 | 121.35 | 311.16 | 500/500 | yes |


## dparallel_entropy_L128

### `dparallel_entropy_L128`

- model_path: `['Zigeng/dParallel-LLaDA-8B-instruct']`
- checkpoint_path: `[]`
- gen_length: [128]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.3 | 26.0 | 37.96 | 91.2 | 500/500 | yes |
| 0.5 | 23.6 | 31.31 | 90.64 | 500/500 | yes |
| 0.7 | 23.2 | 26.91 | 90.57 | 500/500 | yes |
| 1.0 | 20.6 | 22.57 | 88.16 | 500/500 | yes |


## dparallel_entropy_L256

### `dparallel_entropy_L256`

- model_path: `['Zigeng/dParallel-LLaDA-8B-instruct']`
- checkpoint_path: `[]`
- gen_length: [256]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.3 | 33.2 | 54.8 | 171.76 | 500/500 | yes |
| 0.5 | 29.4 | 45.2 | 170.65 | 500/500 | yes |
| 0.7 | 27.8 | 39.09 | 166.06 | 500/500 | yes |
| 1.0 | 22.2 | 33.52 | 161.16 | 500/500 | yes |


## dparallel_entropy_L512

### `dparallel_entropy_L512`

- model_path: `['Zigeng/dParallel-LLaDA-8B-instruct']`
- checkpoint_path: `[]`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.3 | 36.2 | 82.64 | 315.78 | 500/500 | yes |
| 0.5 | 36.8 | 67.8 | 312.94 | 500/500 | yes |
| 0.7 | 30.4 | 59.75 | 306.88 | 500/500 | yes |
| 1.0 | 21.6 | 51.2 | 293.86 | 500/500 | yes |


## dsdpo_fast_sd_math_L256_advantage_17317502

### `dsdpo_fast_sd_math_L256_advantage_17317502_L512eval_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/dsdpo_fast_sd_math_L256_advantage_17317502/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 31.2 | 88.53 | 401.59 | 500/500 | yes |
| 0.7 | 35.6 | 103.76 | 400.67 | 500/500 | yes |
| 0.8 | 39.0 | 126.48 | 401.79 | 500/500 | yes |
| 0.9 | 40.0 | 155.86 | 400.95 | 500/500 | yes |
| 0.95 | 40.8 | 181.15 | 400.37 | 500/500 | yes |
| 0.99 | 40.8 | 234.24 | 400.58 | 500/500 | yes |

### `dsdpo_fast_sd_math_L256_advantage_17317502_L512eval_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/dsdpo_fast_sd_math_L256_advantage_17317502/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 36.0 | 88.48 | 404.48 | 500/500 | yes |
| 0.7 | 36.4 | 104.18 | 400.99 | 500/500 | yes |
| 0.8 | 38.2 | 126.21 | 403.35 | 500/500 | yes |
| 0.9 | 40.0 | 155.53 | 402.83 | 500/500 | yes |
| 0.95 | 40.4 | 181.2 | 402.35 | 500/500 | yes |
| 0.99 | 40.2 | 234.14 | 401.84 | 500/500 | yes |

### `dsdpo_fast_sd_math_L256_advantage_17317502_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/dsdpo_fast_sd_math_L256_advantage_17317502/checkpoint-1000']`
- gen_length: [256]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 30.6 | 57.78 | 235.74 | 500/500 | yes |
| 0.7 | 33.2 | 68.25 | 234.42 | 500/500 | yes |
| 0.8 | 34.6 | 83.01 | 234.98 | 500/500 | yes |
| 0.9 | 35.6 | 101.54 | 234.86 | 500/500 | yes |
| 0.95 | 35.0 | 117.22 | 234.73 | 500/500 | yes |
| 0.99 | 35.2 | 147.5 | 234.8 | 500/500 | yes |

### `dsdpo_fast_sd_math_L256_advantage_17317502_ck1500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/dsdpo_fast_sd_math_L256_advantage_17317502/checkpoint-1500']`
- gen_length: [256]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 31.2 | 57.74 | 234.82 | 500/500 | yes |
| 0.7 | 33.6 | 68.54 | 235.53 | 500/500 | yes |
| 0.8 | 35.0 | 83.33 | 236.02 | 500/500 | yes |
| 0.9 | 35.2 | 102.0 | 236.14 | 500/500 | yes |
| 0.95 | 35.0 | 117.68 | 235.91 | 500/500 | yes |
| 0.99 | 35.4 | 148.26 | 235.91 | 500/500 | yes |

### `dsdpo_fast_sd_math_L256_advantage_17317502_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/dsdpo_fast_sd_math_L256_advantage_17317502/checkpoint-500']`
- gen_length: [256]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 27.6 | 58.7 | 237.13 | 500/500 | yes |
| 0.7 | 33.6 | 68.86 | 235.51 | 500/500 | yes |
| 0.8 | 34.4 | 82.91 | 235.75 | 500/500 | yes |
| 0.9 | 35.6 | 101.57 | 235.65 | 500/500 | yes |
| 0.95 | 35.0 | 117.56 | 235.84 | 500/500 | yes |
| 0.99 | 35.0 | 148.14 | 235.97 | 500/500 | yes |


## sd_math_fastdllm_L256_advantage_ng8_17567133

### `sd_math_fastdllm_L256_advantage_ng8_17567133_L512eval_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L256_advantage_ng8_17567133/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 33.0 | 89.57 | 406.2 | 500/500 | yes |
| 0.7 | 39.4 | 104.12 | 400.45 | 500/500 | yes |
| 0.8 | 39.0 | 125.54 | 400.68 | 500/500 | yes |
| 0.9 | 40.6 | 155.34 | 402.41 | 500/500 | yes |
| 0.95 | 41.2 | 181.12 | 402.03 | 500/500 | yes |
| 0.99 | 41.4 | 234.29 | 401.84 | 500/500 | yes |

### `sd_math_fastdllm_L256_advantage_ng8_17567133_L512eval_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L256_advantage_ng8_17567133/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 31.4 | 89.05 | 402.79 | 500/500 | yes |
| 0.7 | 36.6 | 105.04 | 404.23 | 500/500 | yes |
| 0.8 | 38.8 | 126.5 | 403.92 | 500/500 | yes |
| 0.9 | 40.0 | 155.69 | 403.79 | 500/500 | yes |
| 0.95 | 40.2 | 181.48 | 403.83 | 500/500 | yes |
| 0.99 | 40.2 | 235.12 | 403.3 | 500/500 | yes |


## sd_math_fastdllm_L256_rawreward_ng4_trustregion_20260720_102446

### `sd_math_fastdllm_L256_rawreward_ng4_trustregion_20260720_102446_L512eval_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L256_rawreward_ng4_trustregion_20260720_102446/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 28.2 | 66.57 | 414.29 | 500/500 | yes |
| 0.7 | 30.6 | 75.49 | 415.33 | 500/500 | yes |
| 0.8 | 34.4 | 91.24 | 410.63 | 500/500 | yes |
| 0.9 | 36.6 | 112.77 | 409.91 | 500/500 | yes |
| 0.95 | 36.0 | 134.6 | 411.18 | 500/500 | yes |
| 0.99 | 37.4 | 178.44 | 410.47 | 500/500 | yes |

### `sd_math_fastdllm_L256_rawreward_ng4_trustregion_20260720_102446_L512eval_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L256_rawreward_ng4_trustregion_20260720_102446/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 30.8 | 79.43 | 406.47 | 500/500 | yes |
| 0.7 | 35.2 | 92.28 | 403.55 | 500/500 | yes |
| 0.8 | 38.0 | 111.41 | 405.73 | 500/500 | yes |
| 0.9 | 40.2 | 138.6 | 404.79 | 500/500 | yes |
| 0.95 | 38.8 | 163.23 | 404.64 | 500/500 | yes |
| 0.99 | 39.4 | 212.93 | 404.44 | 500/500 | yes |


## sd_math_fastdllm_L256_rawreward_ng8_17596996

### `sd_math_fastdllm_L256_rawreward_ng8_17596996_L512eval_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L256_rawreward_ng8_17596996/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 24.4 | 59.46 | 412.42 | 500/500 | yes |
| 0.7 | 29.4 | 67.93 | 412.16 | 500/500 | yes |
| 0.8 | 33.2 | 80.04 | 410.62 | 500/500 | yes |
| 0.9 | 35.2 | 98.3 | 408.97 | 500/500 | yes |
| 0.95 | 38.2 | 117.71 | 408.3 | 500/500 | yes |
| 0.99 | 40.4 | 159.45 | 409.31 | 500/500 | yes |

### `sd_math_fastdllm_L256_rawreward_ng8_17596996_L512eval_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L256_rawreward_ng8_17596996/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 27.8 | 73.76 | 402.88 | 500/500 | yes |
| 0.7 | 34.8 | 87.7 | 407.38 | 500/500 | yes |
| 0.8 | 36.4 | 106.23 | 406.44 | 500/500 | yes |
| 0.9 | 38.0 | 131.94 | 407.36 | 500/500 | yes |
| 0.95 | 40.4 | 156.15 | 407.49 | 500/500 | yes |
| 0.99 | 40.0 | 204.78 | 405.8 | 500/500 | yes |


## sd_math_fastdllm_L512_advantage_17555105

### `sd_math_fastdllm_L512_advantage_17555105_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_advantage_17555105/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 31.8 | 90.27 | 407.56 | 500/500 | yes |
| 0.7 | 36.6 | 104.32 | 402.85 | 500/500 | yes |
| 0.8 | 36.8 | 126.03 | 402.78 | 500/500 | yes |
| 0.9 | 39.2 | 155.69 | 404.04 | 500/500 | yes |
| 0.95 | 40.2 | 181.67 | 403.68 | 500/500 | yes |
| 0.99 | 40.2 | 235.69 | 403.39 | 500/500 | yes |

### `sd_math_fastdllm_L512_advantage_17555105_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_advantage_17555105/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 31.2 | 88.93 | 405.05 | 500/500 | yes |
| 0.7 | 36.2 | 104.52 | 402.13 | 500/500 | yes |
| 0.8 | 38.6 | 125.31 | 402.68 | 500/500 | yes |
| 0.9 | 39.4 | 154.79 | 403.57 | 500/500 | yes |
| 0.95 | 39.8 | 181.11 | 403.5 | 500/500 | yes |
| 0.99 | 39.2 | 234.71 | 402.8 | 500/500 | yes |


## sd_math_fastdllm_L512_canvasonly_20260713_223317

### `sd_math_fastdllm_L512_canvasonly_20260713_223317_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_canvasonly_20260713_223317/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 25.2 | 63.17 | 415.34 | 500/500 | yes |
| 0.7 | 32.8 | 70.93 | 415.3 | 500/500 | yes |
| 0.8 | 34.8 | 83.32 | 414.43 | 500/500 | yes |
| 0.9 | 37.4 | 105.28 | 413.26 | 500/500 | yes |
| 0.95 | 38.0 | 126.85 | 413.06 | 500/500 | yes |
| 0.99 | 36.0 | 170.6 | 412.23 | 500/500 | yes |

### `sd_math_fastdllm_L512_canvasonly_20260713_223317_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_canvasonly_20260713_223317/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 30.8 | 76.58 | 409.53 | 500/500 | yes |
| 0.7 | 34.8 | 89.81 | 408.5 | 500/500 | yes |
| 0.8 | 37.4 | 109.87 | 409.72 | 500/500 | yes |
| 0.9 | 40.4 | 136.58 | 409.01 | 500/500 | yes |
| 0.95 | 40.6 | 160.44 | 408.64 | 500/500 | yes |
| 0.99 | 42.8 | 209.59 | 408.56 | 500/500 | yes |


## sd_math_fastdllm_L512_lengrade_20260713_090723

### `sd_math_fastdllm_L512_lengrade_20260713_090723_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_lengrade_20260713_090723/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 27.4 | 64.6 | 408.01 | 500/500 | yes |
| 0.7 | 33.6 | 74.19 | 407.47 | 500/500 | yes |
| 0.8 | 33.2 | 88.42 | 408.15 | 500/500 | yes |
| 0.9 | 35.8 | 110.59 | 405.99 | 500/500 | yes |
| 0.95 | 37.8 | 131.96 | 406.96 | 500/500 | yes |
| 0.99 | 38.8 | 175.64 | 405.99 | 500/500 | yes |

### `sd_math_fastdllm_L512_lengrade_20260713_090723_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_lengrade_20260713_090723/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 33.8 | 78.37 | 407.01 | 500/500 | yes |
| 0.7 | 37.4 | 91.62 | 404.62 | 500/500 | yes |
| 0.8 | 36.6 | 111.22 | 404.9 | 500/500 | yes |
| 0.9 | 39.8 | 138.91 | 406.18 | 500/500 | yes |
| 0.95 | 41.0 | 163.99 | 406.04 | 500/500 | yes |
| 0.99 | 41.2 | 213.78 | 405.88 | 500/500 | yes |


## sd_math_fastdllm_L512_lengrade_target300_17456272

### `sd_math_fastdllm_L512_lengrade_target300_17456272_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_lengrade_target300_17456272/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 29.2 | 66.91 | 410.58 | 500/500 | yes |
| 0.7 | 31.2 | 75.73 | 409.88 | 500/500 | yes |
| 0.8 | 35.2 | 90.24 | 407.27 | 500/500 | yes |
| 0.9 | 37.2 | 114.33 | 406.98 | 500/500 | yes |
| 0.95 | 37.4 | 135.96 | 408.12 | 500/500 | yes |
| 0.99 | 38.2 | 181.6 | 406.69 | 500/500 | yes |

### `sd_math_fastdllm_L512_lengrade_target300_17456272_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_lengrade_target300_17456272/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 31.8 | 80.98 | 409.25 | 500/500 | yes |
| 0.7 | 35.4 | 96.11 | 409.31 | 500/500 | yes |
| 0.8 | 39.0 | 115.23 | 407.65 | 500/500 | yes |
| 0.9 | 40.4 | 141.65 | 405.98 | 500/500 | yes |
| 0.95 | 40.6 | 167.08 | 405.35 | 500/500 | yes |
| 0.99 | 40.4 | 216.92 | 405.41 | 500/500 | yes |


## sd_math_fastdllm_L512_lengrade_target450_17456273

### `sd_math_fastdllm_L512_lengrade_target450_17456273_ck1000`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_lengrade_target450_17456273/checkpoint-1000']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 28.6 | 63.77 | 409.78 | 500/500 | yes |
| 0.7 | 30.2 | 72.43 | 409.98 | 500/500 | yes |
| 0.8 | 32.8 | 86.28 | 407.34 | 500/500 | yes |
| 0.9 | 39.0 | 108.29 | 408.25 | 500/500 | yes |
| 0.95 | 37.6 | 128.98 | 406.83 | 500/500 | yes |
| 0.99 | 38.4 | 172.57 | 405.76 | 500/500 | yes |

### `sd_math_fastdllm_L512_lengrade_target450_17456273_ck500`

- model_path: `['GSAI-ML/LLaDA-8B-Instruct']`
- checkpoint_path: `['../diffu-grpo/checkpoints/sd_math_fastdllm_L512_lengrade_target450_17456273/checkpoint-500']`
- gen_length: [512]

| threshold | accuracy (%) | mean NFE | mean eff. tokens | n_generations | complete |
|---|---|---|---|---|---|
| 0.6 | 32.4 | 78.5 | 404.43 | 500/500 | yes |
| 0.7 | 35.0 | 92.57 | 403.08 | 500/500 | yes |
| 0.8 | 39.2 | 111.78 | 403.75 | 500/500 | yes |
| 0.9 | 38.4 | 139.53 | 406.28 | 500/500 | yes |
| 0.95 | 38.8 | 164.81 | 406.47 | 500/500 | yes |
| 0.99 | 39.2 | 214.27 | 406.44 | 500/500 | yes |
