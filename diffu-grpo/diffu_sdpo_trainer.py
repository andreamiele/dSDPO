"""
DiffusionSDPOReinforceTrainer: donor-distillation SDPO + trajectory REINFORCE
for Masked Diffusion LMs.

Combines two complementary losses:

─── 1. SDPO loss  (_sdpo_loss) ──────────────────────────────────────────────
For each GRPO group that contains at least one correct ("donor") rollout:

    Student : p_θ( · | x, mask(y^0_d, M) )        — WITH gradient
    Teacher : sg[ p_θ( · | x, remask_i(y^0_d) ) ]_i  for each i ∈ M — NO gradient, LOO-final

    per-donor KL = mean_{i ∈ M} KL( student_i || teacher_i^loo )

    group_loss = Σ_d [ V(y^0_d) · kl_d ] / Σ_d V(y^0_d)
               (V = donor reward; binary tasks → unweighted mean over donors)

    total_sdpo = mean over groups

Teacher is the *same* policy forwarded once per masked position i ∈ M, each time
remasking *only* i and leaving every other position (including the rest of M) at
its true y^0 token. This leave-one-out-final teacher is more expensive than a
single clean-sequence forward but avoids the degenerate case where the teacher
can just read an already-visible token off its own input: each teacher_i^loo is
a genuine prediction of i from clean context, and acts as a free soft label
target for the masked student.

─── 2. REINFORCE loss  (_reinforce_loss, active when reinforce_lambda > 0) ──
For every *failed* rollout b in groups that have at least one success:

    advantage_b = reward_b - group_mean_reward          (strictly ≤ 0)
    t ~ U[0, T)
    actions     = tokens committed exactly at step t in rollout b's trajectory
    loss_b      = -advantage_b · mean_{l ∈ actions} log π_θ(y^0_l | x, y^t_b)

    total_rf = reinforce_lambda · mean_b[ loss_b ]

Since advantage_b < 0, minimising loss_b *decreases* log-prob of the actions
taken in failed trajectories. Groups where every rollout failed produce zero
gradient (no anchor baseline).

─── Combined objective ───────────────────────────────────────────────────────
    L = L_SDPO + L_REINFORCE

Cost / memory (MC variant, sd_use_mc=True):
    * 1 student forward  WITH grad  per donor                  (grad memory ≈ GRPO)
    * 1 teacher forward  NO  grad   per masked position |M_d|   (chunked via sd_teacher_chunk_size)
    * 1 student forward  WITH grad  per failed rollout          (same as above)
    NFE per inner step ≈ |donors| + Σ_d |M_d| + |failed|
"""

import numpy as np
import warnings
from typing import Any, Callable, Optional, Union

import torch
import torch.nn.functional as F
import wandb
import os

from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer
from trl import GRPOTrainer
from trl.extras.profiling import profiling_decorator, profiling_context
from torch import nn
from trl.import_utils import is_rich_available
from accelerate.utils import gather, gather_object
from trl.data_utils import is_conversational, maybe_apply_chat_template
from trl.models import unwrap_model_for_generation
from trl.trainer.utils import print_prompt_completions_sample

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class DiffusionSDPOTrainer(GRPOTrainer):
    """
    dLLM-trajectory SDPO trainer (feedback-conditioned teacher).

    New arguments:
        sd_use_mc (bool): MC step sampling (default True). False => sum over all T (ablation).
        sd_divergence (str): 'kl' (reverse-KL KL(student||teacher)) or 'jsd' (symmetric/bounded).
        sd_jsd_beta (float): JSD mixing coefficient (0.5 = symmetric).
        sdpo_lambda (float): scale on the SD loss (reserved for combining with other terms).
        sd_train_threshold (float): fast_dllm rollout confidence threshold (ignored otherwise).
        sdpo_donor_min_correctness_start (float): donor-eligibility threshold at global_step 0
            (default 0.0, i.e. any positive score qualifies early on).
        sdpo_donor_min_correctness_warmup_steps (int): number of optimizer steps over which the
            threshold linearly ramps from `_start` up to `sdpo_donor_min_correctness` (default 0 =
            no annealing, threshold fixed at `sdpo_donor_min_correctness` from the start). Useful
            for partial-credit tasks (sudoku/countdown) where a high static threshold has no donor
            early in training, starving SD training entirely.
        sd_teacher_chunk_size (int): max rows per teacher forward call in `_sdpo_loss` (default 0 =
            single call over all rows). The LOO-final teacher issues one row per masked student
            position, so the teacher batch can be up to `gen_len` times the student batch; chunking
            bounds peak activation memory at the cost of extra sequential forward calls.
    """

    def __init__(
        self,
        model,
        reward_funcs,
        args=None,
        train_dataset=None,
        eval_dataset=None,
        processing_class=None,
        reward_processing_classes=None,
        callbacks=None,
        optimizers=(None, None),
        peft_config=None,
        sd_use_mc: bool = True,
        sd_divergence: str = "kl",
        sd_jsd_beta: float = 0.5,
        sdpo_lambda: float = 1.0,
        sdpo_donor_min_correctness: float = 0.0,
        sdpo_donor_min_correctness_start: float = 0.0,
        sdpo_donor_min_correctness_warmup_steps: int = 0,
        sd_train_threshold: float = 0.9,
        reinforce_lambda: float = 0.0,
        sd_teacher_chunk_size: int = 0,
    ):
        super().__init__(
            model=model,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            reward_processing_classes=reward_processing_classes,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
        )
        self.sd_use_mc = sd_use_mc
        if sd_divergence not in ("kl", "jsd"):
            raise ValueError(f"sd_divergence must be 'kl' or 'jsd', got {sd_divergence!r}")
        self.sd_divergence = sd_divergence
        self.sd_jsd_beta = sd_jsd_beta
        self.sdpo_lambda = sdpo_lambda
        self.sdpo_donor_min_correctness = sdpo_donor_min_correctness
        self.sdpo_donor_min_correctness_start = sdpo_donor_min_correctness_start
        self.sdpo_donor_min_correctness_warmup_steps = sdpo_donor_min_correctness_warmup_steps
        self.sd_train_threshold = sd_train_threshold
        self.reinforce_lambda = reinforce_lambda
        self.sd_teacher_chunk_size = sd_teacher_chunk_size

    def _current_donor_min_correctness(self) -> float:
        """Linearly anneal the donor-eligibility threshold from `_start` up to the configured
        `sdpo_donor_min_correctness` over `_warmup_steps` optimizer steps. Early in training a
        partial-credit policy (sudoku/countdown) rarely clears a high static threshold, so no
        sibling qualifies as donor and SD training never starts; ramping the bar up lets donors
        exist from step 0 while still converging to the intended "largely correct" bar later.
        warmup_steps <= 0 reproduces the prior fixed-threshold behaviour.
        """
        if self.sdpo_donor_min_correctness_warmup_steps <= 0:
            return self.sdpo_donor_min_correctness
        progress = min(1.0, self.state.global_step / self.sdpo_donor_min_correctness_warmup_steps)
        return self.sdpo_donor_min_correctness_start + progress * (
            self.sdpo_donor_min_correctness - self.sdpo_donor_min_correctness_start
        )

    # ------------------------------------------------------------------
    # Diffusion-specific generation helpers (same as self_distill_trainer)
    # ------------------------------------------------------------------

    def add_gumbel_noise(self, logits, temperature, dtype):
        if temperature == 0.0:
            return logits
        logits = logits.to(dtype)
        noise = torch.rand_like(logits, dtype=dtype)
        gumbel_noise = (-torch.log(noise)) ** temperature
        return logits.exp() / gumbel_noise

    def get_num_transfer_tokens(self, mask_index, steps):
        mask_num = mask_index.sum(dim=1, keepdim=True)
        base = mask_num // steps
        remainder = mask_num % steps
        num_transfer_tokens = base.expand(-1, steps).clone()
        if remainder.sum() > 0:
            indices = torch.arange(steps, device=mask_index.device)
            mask = indices.unsqueeze(0) < remainder
            num_transfer_tokens[mask] += 1
        return num_transfer_tokens.to(torch.int64)

    def _prepare_inputs(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        mode = "eval" if self.control.should_evaluate else "train"
        if mode == "train":
            if self.state.global_step % self.num_iterations == 0:
                inputs = self._generate_and_score_completions(inputs)
                self._buffered_inputs[self._step % self.args.gradient_accumulation_steps] = inputs
            else:
                inputs = self._buffered_inputs[self._step % self.args.gradient_accumulation_steps]
            self._step += 1
        else:
            inputs = self._generate_and_score_completions(inputs)
        return inputs

    # ------------------------------------------------------------------
    # Generation: caches trajectory states + per-position commit steps.
    # (No commitment-softmax cache: the teacher here is the feedback-conditioned
    #  forward at train time, not the rollout's own cached prediction.)
    # ------------------------------------------------------------------

    def generate_with_trajectory(
        self,
        model,
        prompt,
        steps=128,
        gen_length=128,
        block_length=128,
        temperature=0.0,
        cfg_scale=0.0,
        remasking="low_confidence",
        mask_id=126336,
        threshold=0.9,
    ):
        """
        Returns:
            x:                 final completion ids [bs, seq_len]
            trajectory_states: [T+1, bs, seq_len]  token-id state at each step
                               ([0]=all-mask canvas y^T, [T]=final y^0)
            commit_steps:      [bs, gen_length]  code-step at which each completion
                               position was committed (-1 if never).
            block_of_step:     [T]  block index active at each denoising step (data-dependent
                               for fast_dllm; equals step//steps_per_block for fixed-step).
        """
        bs = prompt.shape[0]
        dtype = model.dtype
        prompt_len = prompt.shape[1]
        seq_len = prompt_len + gen_length
        device = model.device

        x = torch.full((bs, seq_len), mask_id, dtype=torch.long, device=device)
        x[:, :prompt_len] = prompt.clone()

        assert gen_length % block_length == 0
        num_blocks = gen_length // block_length
        steps_per_block = max(1, steps // num_blocks)

        trajectory_states = [x.clone()]
        commit_steps = torch.full((bs, gen_length), -1, dtype=torch.long, device=device)

        global_step = 0
        block_of_step = []

        for num_block in range(num_blocks):
            start_idx = prompt_len + num_block * block_length
            end_idx = prompt_len + (num_block + 1) * block_length

            block_mask_index = x[:, start_idx:end_idx] == mask_id
            if remasking == "fast_dllm":
                num_transfer_tokens = None
                max_block_steps = block_length
            else:
                num_transfer_tokens = self.get_num_transfer_tokens(block_mask_index, steps_per_block)
                max_block_steps = steps_per_block

            for i in range(max_block_steps):
                mask_index = x == mask_id

                with torch.amp.autocast('cuda', enabled=self.args.fp16):
                    if cfg_scale > 0.0:
                        prompt_position = torch.arange(seq_len, device=device) < prompt_len
                        un_x = x.clone()
                        un_x[:, prompt_position] = mask_id
                        x_ = torch.cat([x, un_x], dim=0)
                        logits = model(x_).logits
                        logits, un_logits = torch.chunk(logits, 2, dim=0)
                        logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                    else:
                        logits = model(x).logits

                    logits_with_noise = self.add_gumbel_noise(
                        logits, temperature=temperature, dtype=dtype
                    )
                    x0 = torch.argmax(logits_with_noise, dim=-1)
                    del logits_with_noise

                    if remasking in ("low_confidence", "fast_dllm"):
                        p = F.softmax(logits.to(dtype), dim=-1)
                        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
                    elif remasking == "random":
                        x0_p = torch.rand(x0.shape, device=device)
                    else:
                        raise NotImplementedError(remasking)

                    x0_p[:, end_idx:] = -np.inf
                    x0 = torch.where(mask_index, x0, x)
                    confidence = torch.where(
                        mask_index, x0_p, torch.full_like(x0_p, -np.inf)
                    )

                    transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                    if remasking == "fast_dllm":
                        for j in range(bs):
                            conf_j = confidence[j]
                            above = conf_j > threshold
                            if above.any():
                                transfer_index[j] = above
                            elif torch.isfinite(conf_j).any():
                                transfer_index[j, torch.argmax(conf_j)] = True
                    else:
                        for j in range(bs):
                            num_tokens = num_transfer_tokens[j, i].item()
                            if num_tokens > 0:
                                _, sel = torch.topk(confidence[j], k=num_tokens)
                                transfer_index[j, sel] = True

                    # Record the commit step for completion positions committed NOW.
                    completion_transfer = transfer_index[:, prompt_len:]  # [bs, gen_len]
                    for b in range(bs):
                        pos = completion_transfer[b].nonzero(as_tuple=True)[0]
                        if len(pos) > 0:
                            commit_steps[b, pos] = global_step

                    x[transfer_index] = x0[transfer_index]
                    del x0, confidence, transfer_index

                trajectory_states.append(x.clone())
                block_of_step.append(num_block)
                global_step += 1

                if remasking == "fast_dllm" and not (x[:, start_idx:end_idx] == mask_id).any():
                    break

        trajectory_states = torch.stack(trajectory_states, dim=0)
        block_of_step = torch.tensor(block_of_step, dtype=torch.long, device=device)
        torch.cuda.empty_cache()
        return x, trajectory_states, commit_steps, block_of_step

    # ------------------------------------------------------------------
    # Rollout + reward + donor selection
    # ------------------------------------------------------------------

    def _generate_and_score_completions(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device

        prompts = [x["prompt"] for x in inputs]
        prompts_text = [
            maybe_apply_chat_template(example, self.processing_class)["prompt"]
            for example in inputs
        ]
        prompt_inputs = self.processing_class(
            text=prompts_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        prompt_inputs = Trainer._prepare_inputs(self, prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        gen_length = self.args.max_completion_length
        block_length = self.args.block_length
        steps = self.args.diffusion_steps
        temperature = self.args.temperature or 0.0
        cfg_scale = self.args.cfg_scale

        # ---------- Generation with trajectory caching ----------
        with unwrap_model_for_generation(self.model_wrapped, self.accelerator) as unwrapped_model:
            generation_batch_size = self.args.generation_batch_size
            if self.args.remasking == "fast_dllm" and prompt_ids.size(0) > generation_batch_size:
                raise ValueError(
                    "fast_dllm rollout decoding needs the whole per-device batch generated "
                    f"in one call (shared denoising schedule). Set generation_batch_size "
                    f">= per-device batch ({prompt_ids.size(0)}); got {generation_batch_size}."
                )
            all_final_ids, all_traj_states, all_commit_steps, all_block_of_step = [], [], [], []
            with torch.no_grad():
                for i in range(0, prompt_ids.size(0), generation_batch_size):
                    end_i = min(i + generation_batch_size, prompt_ids.size(0))
                    batch_prompt_ids = prompt_ids[i:end_i]
                    final_ids, traj_states, c_steps, blk_of_step = self.generate_with_trajectory(
                        model=unwrapped_model,
                        prompt=batch_prompt_ids,
                        steps=steps,
                        gen_length=gen_length,
                        block_length=block_length,
                        temperature=temperature,
                        cfg_scale=cfg_scale,
                        remasking=self.args.remasking,
                        mask_id=self.args.mask_id,
                        threshold=self.sd_train_threshold,
                    )
                    all_final_ids.append(final_ids)
                    all_traj_states.append(traj_states)
                    all_commit_steps.append(c_steps)
                    all_block_of_step.append(blk_of_step)
                    del batch_prompt_ids
                    torch.cuda.empty_cache()

        prompt_completion_ids = torch.cat(all_final_ids, dim=0)
        trajectory_states = torch.cat(all_traj_states, dim=1)   # [T+1, bs, seq_len]
        commit_steps = torch.cat(all_commit_steps, dim=0)        # [bs, gen_len]
        block_of_step = all_block_of_step[0]                     # [T] (shared lockstep schedule)

        prompt_length = prompt_ids.size(1)
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]

        # Mask tokens after first EOS
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        seq_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (seq_indices <= eos_idx.unsqueeze(1)).int()

        # ---------- Reward computation ----------
        completions_text = self.processing_class.batch_decode(
            completion_ids, skip_special_tokens=True
        )
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            reward_func_name = (
                f"reward {reward_func.config._name_or_path.split('/')[-1]}"
                if isinstance(reward_func, nn.Module)
                else reward_func.__name__
            )
            with profiling_context(self, reward_func_name):
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                if reward_func_name == "coding_reward_func":
                    reward_kwargs["cwd_path"] = os.path.join(self.args.output_dir, "execution_files")
                output_reward_func = reward_func(
                    prompts=prompts, completions=completions, step=self._step,
                    run_name=self.args.output_dir, **reward_kwargs,
                )
                output_reward_func = [r if r is not None else torch.nan for r in output_reward_func]
                rewards_per_func[:, i] = torch.tensor(
                    output_reward_func, dtype=torch.float32, device=device
                )

        rewards_per_func = gather(rewards_per_func)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        # ---------- Correctness-only signal (binary) for donor selection ----------
        correctness_idx = None
        for i, rf in enumerate(self.reward_funcs):
            fname = rf.__name__ if not isinstance(rf, nn.Module) else rf.config._name_or_path
            if "correctness" in fname:
                correctness_idx = i
                break
        correctness_rewards = (
            rewards_per_func[:, correctness_idx] if correctness_idx is not None else rewards
        )

        # logging-only std diagnostics
        std_grouped = rewards.view(-1, self.num_generations).std(dim=1)
        std_grouped = std_grouped.repeat_interleave(self.num_generations, dim=0)
        zero_std_ratio = (std_grouped < 1e-6).float().mean().item() if std_grouped.numel() else 0.0

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        correctness_rewards = correctness_rewards[process_slice]  # [bs] local (binary correctness)
        composite_rewards = rewards[process_slice]                # [bs] local (weighted composite)

        # ---------- Build per-group feedback (teacher) prompts ----------
        # Invariant: a group (num_generations consecutive rollouts sharing a prompt) lives entirely
        # on one process (num_generations == per_device_train_batch_size in the configured setup),
        # so a correct donor can be found locally. Correct == correctness reward at its max (2.0).
        bs = len(prompts)
        if bs % self.num_generations != 0:
            raise ValueError(
                f"per-device batch ({bs}) must be a multiple of num_generations "
                f"({self.num_generations}); SDPO donor selection assumes self-contained groups."
            )
        num_groups = bs // self.num_generations
        # "Correct" = the correctness reward fired (> 0). For gsm8k/math this is the binary {0,2}
        # reward (==2). For partial-credit tasks (sudoku/countdown) any positive score qualifies;
        # the composite-max tie-break below then picks the strongest among them.
        is_correct = correctness_rewards > 0                            # [bs] bool
        is_failed = ~is_correct                                         # [bs] bool
        group_of_rollout = torch.arange(bs, device=device) // self.num_generations  # [bs]

        # donor_data_per_group[g] = list of (completion_ids, reward) for every rollout in the
        # group whose correctness reward clears the quality threshold. Using all eligible rollouts
        # (not just the single best) lets the loss weight each by V(y^0), which is the theoretically
        # correct thing for partial-credit tasks (sudoku, countdown) where no rollout may be fully
        # correct but several have meaningfully different quality levels. For binary-reward tasks the
        # single correct rollout(s) still dominate naturally.
        donor_data_per_group: list[list[tuple] | None] = [None] * num_groups
        group_has_donor = torch.zeros(num_groups, dtype=torch.bool, device=device)
        donor_min_correctness = self._current_donor_min_correctness()
        for g in range(num_groups):
            base = g * self.num_generations
            sl = slice(base, base + self.num_generations)
            eligible = (correctness_rewards[sl] >= donor_min_correctness) & is_correct[sl]
            if not eligible.any():
                continue
            donors = [
                (completion_ids[base + i].clone(), correctness_rewards[base + i].item())
                for i in eligible.nonzero(as_tuple=True)[0]
            ]
            donor_data_per_group[g] = donors
            group_has_donor[g] = True

        # ---------- Logging ----------
        mode = "eval" if self.control.should_evaluate else "train"
        completion_length = (
            self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        )
        self._metrics[mode]["completion_length"].append(completion_length)
        self._metrics[mode]["zero_std_ratio"].append(zero_std_ratio)
        self._metrics[mode].setdefault("sdpo_group_has_donor_frac", []).append(
            group_has_donor.float().mean().item() if num_groups else 0.0
        )
        self._metrics[mode].setdefault("sdpo_failed_frac", []).append(is_failed.float().mean().item())
        self._metrics[mode].setdefault("sdpo_donor_min_correctness", []).append(donor_min_correctness)
        for i, reward_func in enumerate(self.reward_funcs):
            fname = (
                reward_func.config._name_or_path.split("/")[-1]
                if isinstance(reward_func, nn.Module) else reward_func.__name__
            )
            self._metrics[mode][f"rewards/{fname}"].append(
                torch.nanmean(rewards_per_func[:, i]).item()
            )
        self._metrics[mode]["reward"].append(rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped.mean().item())

        if self.log_completions and self.state.global_step % self.args.logging_steps == 0:
            prompts_to_log = gather_object(prompts_text)
            completions_to_log = gather_object(completions_text)
            if self.accelerator.is_main_process:
                if is_rich_available():
                    print_prompt_completions_sample(
                        prompts_to_log, completions_to_log, rewards.tolist(), self.state.global_step
                    )
                if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                    import pandas as pd
                    table = {
                        "step": [str(self.state.global_step)] * len(rewards),
                        "prompt": prompts_to_log,
                        "completion": completions_to_log,
                        "reward": rewards.tolist(),
                    }
                    wandb.log({"completions": wandb.Table(dataframe=pd.DataFrame(table))})

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "trajectory_states": trajectory_states,                     # [T+1, bs, seq_len]
            "commit_steps": commit_steps,                               # [bs, gen_len]
            "block_of_step": block_of_step,                             # [T]
            "correctness_rewards": correctness_rewards,                  # [bs] float
            "is_failed": is_failed,                                     # [bs] bool
            "group_of_rollout": group_of_rollout,                       # [bs] long
            "group_has_donor": group_has_donor,                         # [num_groups] bool
            "donor_data_per_group": donor_data_per_group,               # list[list[(ids,reward)]|None]
        }

    # ------------------------------------------------------------------
    # dLLM-ELBO SDPO loss (LOO-on-Donor)
    # ------------------------------------------------------------------

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("DiffusionSDPOReinforceTrainer does not support returning outputs")

        sdpo_loss = self._sdpo_loss(model, inputs)
        loss = sdpo_loss

        if self.reinforce_lambda > 0.0:
            rf_loss = self._reinforce_loss(model, inputs)
            loss = loss + rf_loss
        else:
            rf_loss = None

        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode].setdefault("sdpo_loss", []).append(
            self.accelerator.gather_for_metrics(sdpo_loss.detach()).mean().item()
        )
        if rf_loss is not None:
            self._metrics[mode].setdefault("reinforce_loss", []).append(
                self.accelerator.gather_for_metrics(rf_loss.detach()).mean().item()
            )
        return loss

    def _sdpo_loss(self, model, inputs) -> torch.Tensor:
        """dLLM-ELBO SDPO with LOO-final teacher, V(y^0)-weighted.

        For every eligible donor rollout in each group:
          - Student: model([prompt | donor_y0 with random mask M])          — WITH gradient.
          - Teacher: for each i in M, model([prompt | remask_i(donor_y0)])  — NO gradient, eval mode.
            Only position i is remasked; every other position (including the rest of M) keeps
            its true y^0 token, so the teacher genuinely predicts i from clean context instead
            of reading an already-visible token off its own input.
          - Per-donor KL = mean_i KL(student_i || sg[teacher_i^loo]) for i in M.

        Groups are averaged equally. Within each group the per-donor KL terms are combined
        as a V(y^0)-weighted mean:
            group_loss = sum_d [V(y^0_d) * kl_d] / sum_d V(y^0_d)
        For binary-reward tasks this reduces to an unweighted mean over the correct donors.
        For partial-credit tasks (sudoku, countdown) higher-quality donors pull harder.

        The LOO teacher needs one forward row per masked student position, so its batch can be
        up to `gen_len` times the student batch. `self.sd_teacher_chunk_size` (0 = single call)
        bounds how many teacher rows are forwarded at once; only the logits at each row's own
        remasked position are kept, so chunking also avoids ever materializing a full
        [teacher_rows, gen_len, vocab] tensor.
        """
        prompt_ids = inputs["prompt_ids"]                 # [bs, prompt_len]
        completion_ids = inputs["completion_ids"]         # [bs, gen_len]
        donor_data_per_group = inputs["donor_data_per_group"]
        group_has_donor = inputs["group_has_donor"]       # [num_groups]

        prompt_len = prompt_ids.shape[1]
        gen_len = completion_ids.shape[1]
        device = prompt_ids.device
        num_groups = group_has_donor.shape[0]
        mask_id = self.args.mask_id

        # Build flat lists across all (group, donor) pairs; record group boundaries for aggregation.
        student_seqs: list[torch.Tensor] = []
        mask_pos_list: list[torch.Tensor] = []
        flat_weights: list[float] = []
        group_spans: list[tuple[int, int]] = []  # (start, end) index in flat lists, per group

        # LOO-final teacher rows: one per (donor, masked position), remasking only that position.
        teacher_seqs: list[torch.Tensor] = []
        teacher_target_pos: list[int] = []       # position remasked in the matching teacher row
        teacher_span_of_donor: list[tuple[int, int]] = []  # (start, end) into teacher_seqs, per donor

        for g in range(num_groups):
            if not group_has_donor[g]:
                continue
            base = g * self.num_generations
            prompt_g = prompt_ids[base]             # [prompt_len], shared by all donors in group
            span_start = len(student_seqs)

            for donor_y0, donor_reward in donor_data_per_group[g]:
                # Independent random masking per donor.
                n_mask = torch.randint(1, gen_len + 1, (1,), device=device).item()
                mask_pos = torch.randperm(gen_len, device=device)[:n_mask]

                student_comp = donor_y0.clone()
                student_comp[mask_pos] = mask_id

                student_seqs.append(torch.cat([prompt_g, student_comp]))   # [seq_len]
                mask_pos_list.append(mask_pos)
                flat_weights.append(donor_reward)

                teacher_start = len(teacher_seqs)
                for pos in mask_pos.tolist():
                    teacher_comp = donor_y0.clone()
                    teacher_comp[pos] = mask_id     # remask only this one position
                    teacher_seqs.append(torch.cat([prompt_g, teacher_comp]))
                    teacher_target_pos.append(pos)
                teacher_span_of_donor.append((teacher_start, len(teacher_seqs)))

            group_spans.append((span_start, len(student_seqs)))

        if not student_seqs:
            return model(prompt_ids[:1]).logits.sum() * 0.0

        # ---- Student forward: one batched call WITH gradient ----
        student_batch = torch.stack(student_seqs)    # [N, seq_len]
        with torch.amp.autocast('cuda', enabled=True):
            student_logits = model(student_batch).logits[:, prompt_len:, :].float()   # [N, gen_len, V]

        # ---- Teacher forward: LOO-final, chunked, eval mode, NO gradient ----
        teacher_batch = torch.stack(teacher_seqs)    # [M, seq_len], M = sum_d |mask_pos_d|
        teacher_target_pos_t = torch.tensor(teacher_target_pos, device=device)  # [M]
        chunk_size = self.sd_teacher_chunk_size if self.sd_teacher_chunk_size > 0 else teacher_batch.shape[0]
        was_training = model.training
        model.eval()
        try:
            loo_logits_chunks = []
            with torch.no_grad():
                with torch.amp.autocast('cuda', enabled=True):
                    for start in range(0, teacher_batch.shape[0], chunk_size):
                        chunk = teacher_batch[start:start + chunk_size]
                        chunk_logits = model(chunk).logits[:, prompt_len:, :].float()  # [c, gen_len, V]
                        chunk_pos = teacher_target_pos_t[start:start + chunk_size]
                        loo_logits_chunks.append(
                            chunk_logits[torch.arange(chunk_logits.shape[0], device=device), chunk_pos]
                        )   # [c, V] — only the row's own remasked position is kept
            loo_logits = torch.cat(loo_logits_chunks, dim=0)   # [M, V]
        finally:
            model.train(was_training)

        # ---- Per-donor KL: student at each masked position vs. its LOO teacher ----
        flat_kl: list[torch.Tensor] = []
        for i, mask_pos in enumerate(mask_pos_list):
            t_start, t_end = teacher_span_of_donor[i]
            # Row k of this donor's teacher span was remasked at mask_pos[k] (same build order),
            # so loo_logits[t_start:t_end] already lines up 1:1 with mask_pos.
            div = self._divergence(
                student_logits[i][mask_pos],           # [n_mask, V] — carries grad
                loo_logits[t_start:t_end],              # [n_mask, V] — no grad
            )                                            # [n_mask]
            flat_kl.append(div.mean())

        # ---- V(y^0)-weighted mean within each group, then mean across groups ----
        kl_per_group: list[torch.Tensor] = []
        for start, end in group_spans:
            w = torch.tensor(flat_weights[start:end], device=device)   # [n_donors_in_group]
            kl = torch.stack(flat_kl[start:end])                        # [n_donors_in_group]
            kl_per_group.append((w * kl).sum() / w.sum())

        return self.sdpo_lambda * torch.stack(kl_per_group).mean()

    def _reinforce_loss(self, model, inputs) -> torch.Tensor:
        """Trajectory REINFORCE on failed rollouts.

        For each failed rollout b in groups that have at least one success:
          - advantage_b = reward_b - group_mean_reward  (strictly negative here)
          - Sample one denoising step t ~ U[0, T)
          - action = tokens committed at exactly step t in rollout b's trajectory
          - loss_b = -advantage_b * mean_{l in U_t^b} log π_θ(y_l^0 | x, y^t_b)
        Final loss = reinforce_lambda * mean_b[loss_b]

        Groups where ALL rollouts failed have group_mean = 0, so advantage = 0 for every
        member: those groups produce no gradient (the cold-start problem). This is correct —
        we cannot push the model in a meaningful direction without any success to anchor the
        baseline.
        """
        trajectory_states = inputs["trajectory_states"]     # [T+1, bs, seq_len]
        commit_steps = inputs["commit_steps"]               # [bs, gen_len]
        completion_ids = inputs["completion_ids"]           # [bs, gen_len]
        completion_mask = inputs["completion_mask"]         # [bs, gen_len]
        correctness_rewards = inputs["correctness_rewards"] # [bs]
        is_failed = inputs["is_failed"]                     # [bs]
        group_of_rollout = inputs["group_of_rollout"]       # [bs]

        T = trajectory_states.shape[0] - 1
        bs, gen_len = commit_steps.shape
        prompt_len = inputs["prompt_ids"].shape[1]
        device = trajectory_states.device
        num_groups = inputs["group_has_donor"].shape[0]

        # Per-group mean reward (baseline). scatter_add is O(bs) and avoids a Python loop.
        group_reward_sum = torch.zeros(num_groups, device=device).scatter_add(
            0, group_of_rollout, correctness_rewards
        )
        group_count = torch.zeros(num_groups, device=device).scatter_add(
            0, group_of_rollout, torch.ones(bs, device=device)
        )
        baseline = (group_reward_sum / group_count.clamp(min=1))[group_of_rollout]  # [bs]
        advantage = correctness_rewards - baseline  # [bs]; ≤ 0 for failed rollouts

        # Keep only failed rollouts whose group has at least one success (advantage < 0).
        # All-failed groups produce advantage = 0 - 0 = 0 → no signal → skip cleanly.
        failed_idx = (is_failed & (advantage < 0)).nonzero(as_tuple=True)[0]   # [n_useful]
        if failed_idx.numel() == 0:
            # Nothing to train on; dummy forward so DDP all-reduce doesn't hang.
            return model(inputs["prompt_ids"][:1]).logits.sum() * 0.0

        # Sample one noise level t per rollout, then fetch the trajectory state y^t.
        t_per = torch.randint(0, T, (failed_idx.shape[0],), device=device)    # [n_useful]
        states = trajectory_states[t_per, failed_idx]                         # [n_useful, seq_len]

        # Forward on failed states WITH gradient.
        with torch.amp.autocast('cuda', enabled=True):
            logits = model(states).logits[:, prompt_len:, :].float()   # [n_useful, gen_len, V]

        # Positions committed exactly at the sampled step t (the "actions" taken at that step).
        committed_at_t = (commit_steps[failed_idx] == t_per.unsqueeze(1))      # [n_useful, gen_len]
        valid = committed_at_t & completion_mask[failed_idx].bool()            # [n_useful, gen_len]

        if not valid.any():
            return logits.sum() * 0.0

        # Log-prob of the committed tokens under the current policy.
        targets = completion_ids[failed_idx]                                   # [n_useful, gen_len]
        log_probs = F.log_softmax(logits, dim=-1)                              # [n_useful, gen_len, V]
        token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)    # [n_useful, gen_len]

        # Normalize by the number of committed positions so rollouts at sparse steps don't
        # dominate, then scale by (negative) advantage.
        n_committed = valid.float().sum(dim=-1).clamp(min=1)                  # [n_useful]
        step_lp = (token_lp * valid.float()).sum(dim=-1) / n_committed        # [n_useful]
        adv = advantage[failed_idx]                                            # [n_useful], all < 0

        # Minimize -advantage * log_prob. Since advantage < 0 this reduces log_prob,
        # i.e. the model becomes less likely to make the same decisions in the same context.
        return self.reinforce_lambda * -(adv * step_lp).mean()

    def _divergence(self, student_logits, teacher_logits):
        """Per-position divergence over the full vocab. student carries grad; teacher is sg."""
        student_logp = F.log_softmax(student_logits, dim=-1)   # [N, V]
        if self.sd_divergence == "jsd":
            student_p = student_logp.exp()
            teacher_p = F.softmax(teacher_logits, dim=-1)
            b = self.sd_jsd_beta
            m = b * teacher_p + (1.0 - b) * student_p
            log_m = torch.log(m.clamp(min=1e-10))
            teacher_logp = torch.log(teacher_p.clamp(min=1e-10))
            kl_t_m = (teacher_p * (teacher_logp - log_m)).sum(dim=-1)
            kl_s_m = (student_p * (student_logp - log_m)).sum(dim=-1)
            return b * kl_t_m + (1.0 - b) * kl_s_m
        # reverse-KL KL(student || teacher)
        teacher_logp = F.log_softmax(teacher_logits, dim=-1)
        student_p = student_logp.exp()
        return (student_p * (student_logp - teacher_logp)).sum(dim=-1)
