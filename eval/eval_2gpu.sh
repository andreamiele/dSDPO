CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --nproc_per_node 2 \
  --master_port 29411 \
  eval.py \
  --dataset gsm8k \
  --batch_size 8 \
  --gen_length 256 \
  --block_length 32 \
  --remasking fast_dllm \
  --threshold 0.9 \
  --model_path GSAI-ML/LLaDA-8B-Instruct \
  --checkpoint_path /users/staff/dmi-dmi/xu0005/d1/diffu-grpo/checkpoints/sdpo_traj_gsm8k_fastdllm_L256_2gpu_20260619_173537/checkpoint-3736 \
  --output_dir eval_results/sd_gsm8k_test