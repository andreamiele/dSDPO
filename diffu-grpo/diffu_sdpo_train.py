"""
Training script for DiffusionSDPOReinforceTrainer (dLLM-trajectory SDPO + REINFORCE).

Two-term loss:
  SDPO      : KL(student(prompt+masked_donor) || sg[teacher_i^loo]) for each masked position i,
              where teacher_i^loo = model(prompt + remask_i(donor_y0)) — LOO-final teacher —
              on correct donor rollouts. No feedback re-prompting (simpler than sdpo_traj).
  REINFORCE : -advantage * log π(token | y^t) on failed rollouts with negative advantage.
              Disabled when reinforce_lambda=0.0 (pure SDPO ablation).

Usage:
    accelerate launch --config_file accelerate_2gpu.yaml diffu_sdpo_train.py \
        --config slurm_scripts/sdpo_reinforce_gsm8k_fastdllm_L256.yaml \
        --model_path GSAI-ML/LLaDA-8B-Instruct \
        --dataset gsm8k \
        --run_name sdpo_reinforce_gsm8k_L256 \
        --output_dir checkpoints/sdpo_reinforce_gsm8k_L256
"""

import os
import torch
import warnings
from dataclasses import dataclass, field

from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from trl import TrlParser, ModelConfig
from peft import LoraConfig

from diffu_sdpo_trainer import DiffusionSDPOTrainer
from diffu_grpo_config import DiffuGRPOConfig
from reward_func import (
    xmlcount_reward_func,
    soft_format_reward_func,
    strict_format_reward_func,
    int_reward_func,
    correctness_reward_func,
    countdown_reward_func,
    correctness_reward_func_math,
    sudoku_reward_func,
    boxed_and_answer_tags_format_reward,
    coding_reward_func,
)
from data_utils import (
    get_gsm8k_questions,
    get_countdown_questions,
    get_sudoku_questions,
    get_math_questions,
    get_code_questions,
    set_random_seed,
)


@dataclass
class SDPOReinforceConfig(DiffuGRPOConfig):
    """Extends DiffuGRPOConfig with DiffusionSDPOReinforceTrainer args."""

    sd_use_mc: bool = field(
        default=True,
        metadata={"help": "Monte Carlo step sampling (one t per rollout). False = sum over all T."},
    )
    sd_divergence: str = field(
        default="kl",
        metadata={"help": "'kl' (reverse-KL KL(student||teacher)) or 'jsd' (symmetric/bounded)."},
    )
    sd_jsd_beta: float = field(
        default=0.5,
        metadata={"help": "JSD mixing coefficient beta (0.5 = symmetric); ignored when sd_divergence='kl'."},
    )
    sdpo_lambda: float = field(
        default=1.0,
        metadata={"help": "Scale on the SDPO KL loss."},
    )
    sdpo_donor_min_correctness: float = field(
        default=0.0,
        metadata={
            "help": "Minimum correctness reward a sibling must reach to qualify as donor. "
            "Default 0.0: any positive correctness score qualifies. Raise to 0.7-0.8 for "
            "partial-credit tasks (sudoku/countdown)."
        },
    )
    sdpo_donor_min_correctness_start: float = field(
        default=0.0,
        metadata={"help": "Donor-eligibility threshold at step 0 when warmup annealing is enabled."},
    )
    sdpo_donor_min_correctness_warmup_steps: int = field(
        default=0,
        metadata={
            "help": "Linearly ramp donor threshold from _start up to sdpo_donor_min_correctness "
            "over this many optimizer steps. 0 disables annealing (threshold fixed from step 0)."
        },
    )
    sd_train_threshold: float = field(
        default=0.9,
        metadata={"help": "fast_dllm rollout confidence threshold (ignored for other remaskings)."},
    )
    reinforce_lambda: float = field(
        default=0.0,
        metadata={
            "help": "Scale on the REINFORCE loss applied to failed rollouts. "
            "0.0 disables the term (pure SDPO)."
        },
    )
    sd_teacher_chunk_size: int = field(
        default=0,
        metadata={
            "help": "Max rows per LOO-final teacher forward call in _sdpo_loss. The teacher issues "
            "one row per masked student position, so its batch can be up to gen_len times the "
            "student batch. 0 = single forward over all rows; set a positive value (e.g. 32) to "
            "bound peak activation memory at the cost of extra sequential no_grad forward calls."
        },
    )


def main(config: SDPOReinforceConfig, model_config: ModelConfig):
    set_random_seed(config.seed)

    # --- Dataset & reward functions ---
    if config.dataset == "gsm8k":
        dataset = get_gsm8k_questions("train")
        reward_functions = [
            xmlcount_reward_func,
            soft_format_reward_func,
            strict_format_reward_func,
            int_reward_func,
            correctness_reward_func,
        ]
    elif config.dataset == "countdown":
        dataset = get_countdown_questions("train")
        reward_functions = [countdown_reward_func]
    elif config.dataset == "sudoku":
        dataset = get_sudoku_questions()
        reward_functions = [sudoku_reward_func]
    elif config.dataset == "math":
        dataset = get_math_questions("train")
        reward_functions = [correctness_reward_func_math, boxed_and_answer_tags_format_reward]
    elif config.dataset == "code":
        dataset = get_code_questions()
        reward_functions = [xmlcount_reward_func, coding_reward_func]
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")

    dataset = dataset.shuffle(seed=config.seed)
    if config.dataset in ["countdown", "sudoku"]:
        train_set = dataset.select(range(0, len(dataset) - 500))
    else:
        train_set = dataset

    # --- Model & tokenizer ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bnb_config = None
    if model_config.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModel.from_pretrained(
        config.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config,
    ).to(device)

    tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=model_config.lora_dropout,
    )

    trainer = DiffusionSDPOTrainer(
        args=config,
        model=model,
        peft_config=peft_config,
        reward_funcs=reward_functions,
        train_dataset=train_set,
        processing_class=tokenizer,
        sd_use_mc=config.sd_use_mc,
        sd_divergence=config.sd_divergence,
        sd_jsd_beta=config.sd_jsd_beta,
        sdpo_lambda=config.sdpo_lambda,
        sdpo_donor_min_correctness=config.sdpo_donor_min_correctness,
        sdpo_donor_min_correctness_start=config.sdpo_donor_min_correctness_start,
        sdpo_donor_min_correctness_warmup_steps=config.sdpo_donor_min_correctness_warmup_steps,
        sd_train_threshold=config.sd_train_threshold,
        reinforce_lambda=config.reinforce_lambda,
        sd_teacher_chunk_size=config.sd_teacher_chunk_size,
    )

    if config.save_steps % config.num_iterations != 0:
        warnings.warn(
            f"save_steps ({config.save_steps}) is not divisible by num_iterations "
            f"({config.num_iterations})."
        )

    trainer.train()


if __name__ == "__main__":
    parser = TrlParser((SDPOReinforceConfig, ModelConfig))
    config, model_config = parser.parse_args_and_config()
    main(config=config, model_config=model_config)
