CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --nproc_per_node 2 \
  --master_port 29411 \
  eval.py \
  --dataset gsm8k \
  --batch_size 8 \
  --gen_length 128 \
  --diffusion_steps 32 \
  --model_path GSAI-ML/LLaDA-8B-Instruct \
  --checkpoint_path /users/staff/dmi-dmi/xu0005/d1/diffu-grpo/checkpoints/sd_gsm8k_larger_ref_kl_2gpu/checkpoint-1868 \
  --output_dir eval_results/sd_gsm8k_test