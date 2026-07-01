"""
Training script for SDPOTrajectoryTrainer (dLLM-trajectory SDPO with feedback f).

f = a correct sibling rollout from the same GRPO group ("without rich environment
feedback", SDPO arXiv:2601.20802). Goal: raise the performance ceiling (research
question R2), not accelerate inference.

Usage:
    accelerate launch --config_file accelerate_2gpu.yaml sdpo_traj_train.py \
        --config slurm_scripts/sdpo_traj_gsm8k.yaml \
        --model_path GSAI-ML/LLaDA-8B-Instruct \
        --dataset gsm8k \
        --run_name sdpo_traj_gsm8k \
        --output_dir checkpoints/sdpo_traj_gsm8k
"""

import os
import torch
import warnings
from dataclasses import dataclass, field

from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from trl import TrlParser, ModelConfig
from peft import LoraConfig

from sdpo_traj_trainer import (
    SDPOTrajectoryTrainer,
    DEFAULT_FEEDBACK_TEMPLATE,
    PARTIAL_CREDIT_FEEDBACK_TEMPLATE,
)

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
    reward_len,
    coding_reward_func,
)
from data_utils import (
    get_gsm8k_questions,
    get_countdown_questions,
    get_sudoku_questions,
    set_random_seed,
    get_math_questions,
    get_code_questions,
)


@dataclass
class SDPOTrajConfig(DiffuGRPOConfig):
    """Extends DiffuGRPOConfig with dLLM-trajectory SDPO (feedback-conditioned teacher) args."""

    sd_use_mc: bool = field(
        default=True,
        metadata={"help": "Monte Carlo step sampling (one t per rollout). False = sum over all T."},
    )
    sd_divergence: str = field(
        default="kl",
        metadata={
            "help": "Distillation divergence: 'kl' (reverse-KL KL(student||teacher)) or "
            "'jsd' (symmetric/bounded generalized Jensen-Shannon)."
        },
    )
    sd_jsd_beta: float = field(
        default=0.5,
        metadata={"help": "JSD mixing coefficient beta (0.5 = symmetric) when sd_divergence='jsd'."},
    )
    sdpo_lambda: float = field(
        default=1.0,
        metadata={"help": "Scale on the SD loss (reserved for combining with other objectives)."},
    )
    sdpo_feedback_template: str = field(
        default=DEFAULT_FEEDBACK_TEMPLATE,
        metadata={
            "help": "Template inserting the correct sibling solution as feedback f (SDPO Table 2, "
            "no-rich-feedback reduction). Must contain '{solution}'."
        },
    )
    sdpo_max_feedback_tokens: int = field(
        default=256,
        metadata={"help": "Truncate the donor solution to this many tokens (bounds teacher seq len)."},
    )
    sdpo_dont_reprompt_on_self_success: bool = field(
        default=True,
        metadata={
            "help": "SDPO behaviour. True: only FAILED rollouts are distilled toward the "
            "feedback-conditioned teacher (correct rollouts -> teacher==student -> no gradient). "
            "False: distill all rollouts in a group that has a donor."
        },
    )
    sdpo_position_set: str = field(
        default="masked",
        metadata={
            "help": "Which masked positions contribute. 'masked' (M_t: every position still masked "
            "at y^t -- dense) or 'unmasked' (U_t: only positions committed at this exact step -- the "
            "formula's literal inner set)."
        },
    )
    sdpo_donor_min_correctness: float = field(
        default=0.0,
        metadata={
            "help": "Minimum correctness score (post per-task reward, e.g. sudoku's "
            "correct_cells/empty_cells) a sibling must reach to be eligible as the donor. Default "
            "0.0 reproduces prior behaviour (any positive score qualifies). For partial-credit "
            "tasks (sudoku/countdown), raise this (e.g. 0.7-0.8) so the donor is 'largely correct' "
            "rather than an arbitrary correct-on-one-cell sibling. If no sibling in a group clears "
            "the threshold, that group gets no donor (same as having no correct sibling at all)."
        },
    )
    sdpo_donor_min_correctness_start: float = field(
        default=0.0,
        metadata={
            "help": "Donor-eligibility threshold at global_step 0 when annealing is enabled "
            "(see sdpo_donor_min_correctness_warmup_steps). Default 0.0."
        },
    )
    sdpo_donor_min_correctness_warmup_steps: int = field(
        default=0,
        metadata={
            "help": "Linearly ramp the donor-eligibility threshold from "
            "sdpo_donor_min_correctness_start up to sdpo_donor_min_correctness over this many "
            "optimizer steps. Default 0 disables annealing (threshold fixed at "
            "sdpo_donor_min_correctness from the start). For partial-credit tasks (sudoku/"
            "countdown), a high static threshold can have zero eligible donors early in training "
            "(the policy hasn't learned to solve much yet), starving SD training entirely; "
            "annealing lets donors exist from step 0 while still converging to the intended bar."
        },
    )
    sd_train_threshold: float = field(
        default=0.9,
        metadata={"help": "fast_dllm rollout confidence threshold (ignored for other remaskings)."},
    )
    sd_robust_correctness: bool = field(
        default=False,
        metadata={
            "help": (
                "Correctness scoring used for donor selection / dont_reprompt gating. False "
                "(default): strict exact-string match (reproduces 186705). True: robust numeric "
                "extraction matching the eval scorer (\\boxed -> <answer> -> regex number), so "
                "verbose-but-correct answers score correctly. Required at L=256 (natural verbose "
                "answers) — strict otherwise marks most correct rollouts failed and starves the "
                "donor pool. Plumbed to reward_func via the SD_ROBUST_CORRECTNESS env var."
            )
        },
    )


def main(config: SDPOTrajConfig, model_config: ModelConfig):
    set_random_seed(config.seed)

    # Surface robust-correctness to reward_func.correctness_reward_func via env (reward funcs
    # don't receive the config object). Robust numeric scoring matches the eval; needed at L=256.
    if config.sd_robust_correctness:
        os.environ["SD_ROBUST_CORRECTNESS"] = "1"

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
        # countdown_reward_func gives partial credit (format_score=0.1 for a valid-but-wrong-result
        # equation), so a donor passing is_correct = reward > 0 isn't guaranteed fully correct.
        if config.sdpo_feedback_template == DEFAULT_FEEDBACK_TEMPLATE:
            config.sdpo_feedback_template = PARTIAL_CREDIT_FEEDBACK_TEMPLATE
    elif config.dataset == "sudoku":
        dataset = get_sudoku_questions()
        reward_functions = [sudoku_reward_func]
        # sudoku_reward_func gives continuous partial credit (correct_cells / empty_cells), so a
        # donor passing is_correct = reward > 0 isn't guaranteed fully correct.
        if config.sdpo_feedback_template == DEFAULT_FEEDBACK_TEMPLATE:
            config.sdpo_feedback_template = PARTIAL_CREDIT_FEEDBACK_TEMPLATE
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

    trainer = SDPOTrajectoryTrainer(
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
        sdpo_feedback_template=config.sdpo_feedback_template,
        sdpo_max_feedback_tokens=config.sdpo_max_feedback_tokens,
        sdpo_dont_reprompt_on_self_success=config.sdpo_dont_reprompt_on_self_success,
        sdpo_position_set=config.sdpo_position_set,
        sdpo_donor_min_correctness=config.sdpo_donor_min_correctness,
        sdpo_donor_min_correctness_start=config.sdpo_donor_min_correctness_start,
        sdpo_donor_min_correctness_warmup_steps=config.sdpo_donor_min_correctness_warmup_steps,
        sd_train_threshold=config.sd_train_threshold,
    )

    if config.save_steps % config.num_iterations != 0:
        warnings.warn(
            f"save_steps ({config.save_steps}) is not divisible by num_iterations "
            f"({config.num_iterations})."
        )

    trainer.train()


if __name__ == "__main__":
    parser = TrlParser((SDPOTrajConfig, ModelConfig))
    config, model_config = parser.parse_args_and_config()
    main(config=config, model_config=model_config)
