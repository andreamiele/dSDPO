"""
SelfDistillTrainer: Trajectory-Internal Self-Distillation for Masked Diffusion LMs.

Core idea:
  At each masked position i, the model's prediction becomes sharper as more context
  is committed along the reverse process. The "commitment softmax" p_i^com — the
  model's prediction at i right before it is unmasked — serves as a teacher for all
  earlier (noisier) predictions at the same position on the same trajectory.

  Policy likelihood is computed via factorization through the diffusion process: 
  p(y) = Π_i p(y_i | y^{s_i}), where s_i is the step at which position i was committed. 
  The PG loss on p(y_i | y^{s_i}) is weighted by the GRPO advantage and clipped by 
  PPO epsilon based on the importance ratio between commit-step policy and rollout policy.

Monte Carlo (MC) variant:
  Sample one diffusion step t per rollout. Run ONE gradient-enabled forward on
  trajectory_states[t], matching the NFE cost of wd1 / standard GRPO.
"""

from statistics import mode

import numpy as np
import warnings
from typing import Any, Callable, Optional, Union

import torch
import torch.nn.functional as F
import wandb
import os

from transformers import PreTrainedModel, PreTrainedTokenizerBase, TrainerCallback, Trainer
from datasets import Dataset, IterableDataset
from trl import GRPOTrainer
from trl.trainer.grpo_config import GRPOConfig
from trl.extras.profiling import profiling_decorator, profiling_context
from transformers.utils import is_peft_available
from torch import nn
from trl.import_utils import is_rich_available
from accelerate.utils import gather, gather_object
from trl.data_utils import is_conversational, maybe_apply_chat_template
from trl.models import unwrap_model_for_generation
from trl.trainer.utils import (
    print_prompt_completions_sample,
)

if is_peft_available():
    from peft import PeftConfig

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

# Number of top-K logits to cache per position for the commitment softmax.
# Full vocab (e.g. 1e5) costs ~200 MB/rollout in bf16.
# Top-32 costs ~13 MB/rollout with negligible signal loss (paper Section 4).
DEFAULT_TOP_K_CACHE = 32


class SelfDistillPGTrainer(GRPOTrainer):
    """
    Self-Distillation Trainer for Masked Diffusion Language Models.

    Inherits directly from GRPOTrainer (TRL) and overrides generation and loss
    with a trajectory-internal KL distillation objective.

    New arguments (passed via DiffuGRPOConfig or sub-classed config):
        sd_top_k_cache (int): Top-K logits to cache for commitment softmax (default 32).
        sd_lambda (float):   Weight on self-distillation loss.
        pg_lambda (float):   Weight on FCL policy-gradient loss.  Set to 0.0 to
                             replicate the original SD-only behaviour.
        ppo_clip_range (float): PPO epsilon for clipping the importance ratio (default 0.2).
        sd_use_mc (bool):    Use Monte Carlo step sampling (default True, recommended).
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
        sd_top_k_cache: int = DEFAULT_TOP_K_CACHE,
        sd_lambda: float = 1.0,
        pg_lambda: float = 1.0,
        ppo_clip_range: float = 0.2,
        sd_use_mc: bool = True,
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
        self.sd_top_k_cache = sd_top_k_cache
        self.sd_lambda = sd_lambda
        self.pg_lambda = pg_lambda
        self.ppo_clip_range = ppo_clip_range
        self.sd_use_mc = sd_use_mc

        if self.num_iterations > 1:
            warnings.warn(
                "SelfDistillPGTrainer: num_iterations > 1 is supported but each iteration "
                "re-samples a new MC step t, so the trajectory data is reused across iterations. "
                "Consider num_iterations=1 for cleaner semantics."
            )

    # ------------------------------------------------------------------
    # Helpers brought in from DiffuGRPOTrainer (diffusion-specific utils).
    # forward_process / _get_per_token_logps are NOT needed here.
    # ------------------------------------------------------------------

    def add_gumbel_noise(self, logits, temperature, dtype):
        """
        The Gumbel max is a method for sampling categorical distributions.
        According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
        Thus, we use float64.
        """
        if temperature == 0.0:
            return logits       # Skip noise when temperature is 0
        logits = logits.to(dtype)
        noise = torch.rand_like(logits, dtype=dtype)
        gumbel_noise = (-torch.log(noise)) ** temperature
        return logits.exp() / gumbel_noise

    def get_num_transfer_tokens(self, mask_index, steps):
        """
        Precompute the number of tokens to transition at each step.
        """
        mask_num = mask_index.sum(dim=1, keepdim=True)
        base = mask_num // steps
        remainder = mask_num % steps

        # Create tensor once and modify in-place
        num_transfer_tokens = base.expand(-1, steps).clone()

        # Handle remainder more efficiently
        if remainder.sum() > 0:
            indices = torch.arange(steps, device=mask_index.device)
            mask = indices.unsqueeze(0) < remainder
            num_transfer_tokens[mask] += 1
            
        return num_transfer_tokens.to(torch.int64)

    def _prepare_inputs(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        """
        Buffer generated completions across num_iterations inner updates so that
        generation (the expensive part) only runs once every num_iterations steps.
        """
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
    # Modified generation: caches commitment softmaxes + trajectory states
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
        top_k_cache=DEFAULT_TOP_K_CACHE,
    ):
        """
        Drop-in replacement for `generate()` that additionally returns:

        trajectory_states: LongTensor [T+1, bs, seq_len]
            Full token-id states at each diffusion step (integers, cheap to store).
            trajectory_states[0]  = initial all-masked canvas  (= y^T in paper)
            trajectory_states[s]  = state after s denoising steps
            trajectory_states[T]  = final output               (= y^0 in paper)

        commit_softmax_values: FloatTensor [bs, gen_length, top_k_cache]
        commit_softmax_indices: LongTensor  [bs, gen_length, top_k_cache]
            Top-K softmax values/indices of p_i^com for each completion position i.
            p_i^com = the model's softmax at position i at the step when i was committed.

        commit_steps: LongTensor [bs, gen_length]
            The code-step index at which each completion position was committed.
            Positions never committed (shouldn't happen) are left as -1.

        commit_old_logp: FloatTensor [bs, gen_length]
            log p_old(y_i | y^{s_i}) — the softmax log-prob of the committed token
            under the rollout policy at the moment of commitment.  Used as the
            old-policy denominator in the FCL importance-sampling ratio.
        """
        with torch.amp.autocast('cuda', enabled=True):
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

            # trajectory_states[0] = initial state (all completion positions masked)
            trajectory_states = [x.clone()]

            # Storage for commitment softmaxes (top-K approximation)
            commit_softmax_values = torch.zeros(
                bs, gen_length, top_k_cache, device=device, dtype=torch.float32
            )
            commit_softmax_indices = torch.zeros(
                bs, gen_length, top_k_cache, device=device, dtype=torch.long
            )
            commit_steps = torch.full((bs, gen_length), -1, dtype=torch.long, device=device)
            
            # Exact old-policy log-prob of the committed token at its commit step.
            commit_old_logp = torch.zeros((bs, gen_length), dtype=torch.float32, device=device)

            global_step = 0

            for num_block in range(num_blocks):
                start_idx = prompt_len + num_block * block_length
                end_idx = prompt_len + (num_block + 1) * block_length

                block_mask_index = x[:, start_idx:end_idx] == mask_id
                num_transfer_tokens = self.get_num_transfer_tokens(block_mask_index, steps_per_block)

                for i in range(steps_per_block):
                    torch.cuda.empty_cache()
                    mask_index = x == mask_id

                    with torch.amp.autocast('cuda', enabled=self.args.fp16):
                        # --- Forward pass (same as parent generate) ---
                        if cfg_scale > 0.0:
                            prompt_position = torch.arange(seq_len, device=device) < prompt_len
                            un_x = x.clone()
                            un_x[:, prompt_position] = mask_id
                            x_ = torch.cat([x, un_x], dim=0)
                            logits = model(x_).logits
                            logits, un_logits = torch.chunk(logits, 2, dim=0)
                            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                        else:
                            logits = model(x).logits  # [bs, seq_len, V]

                        # Commitment softmax for completion positions (before committing)
                        # p_i^com = softmax(logits[:, prompt_len+i, :]) at this step
                        completion_logits = logits[:, prompt_len:, :].float()         # [bs, gen_len, V]
                        completion_softmax = F.softmax(completion_logits, dim=-1)     # [bs, gen_len, V]
                        # completion_log_softmax = F.log_softmax(completion_logits, dim=-1)  # [bs, gen_len, V]
                        completion_log_softmax = F.log_softmax(completion_logits.to(torch.float32), dim=-1)

                        # --- Sampling (identical to parent) ---
                        logits_with_noise = self.add_gumbel_noise(
                            logits, temperature=temperature, dtype=dtype
                        )                                                   # [bs, seq_len, V]
                        x0 = torch.argmax(logits_with_noise, dim=-1)        # [bs, seq_len]
                        x0_completion = x0[:, prompt_len:]                  # [bs, gen_len]
                        del logits_with_noise

                        if remasking == "low_confidence":
                            p = F.softmax(logits.to(dtype), dim=-1)         # [bs, seq_len, V]
                            x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)  # [bs, seq_len], prob of sampled token
                        elif remasking == "random":
                            x0_p = torch.rand(x0.shape, device=device)
                        else:
                            raise NotImplementedError(remasking)

                        # get confidence at masked positions only
                        x0_p[:, end_idx:] = -np.inf
                        x0 = torch.where(mask_index, x0, x)
                        confidence = torch.where(
                            mask_index, x0_p, torch.full_like(x0_p, -np.inf)
                        )

                        # Determine which tokens to transfer from x0 to x based on confidence and num_transfer_tokens
                        transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                        for j in range(bs):
                            num_tokens = num_transfer_tokens[j, i].item()
                            if num_tokens > 0:
                                _, sel = torch.topk(confidence[j], k=num_tokens)
                                transfer_index[j, sel] = True

                        # --- Cache p_i^com for positions being committed NOW ---
                        # transfer_index[:, prompt_len:] marks which completion positions
                        # are being committed at this step => their commitment softmax
                        # is the current completion_softmax at those positions.
                        completion_transfer = transfer_index[:, prompt_len:]  # [bs, gen_len]
                        if top_k_cache > 0:
                            topk_vals, topk_idx = torch.topk(
                                completion_softmax, k=top_k_cache, dim=-1
                            )  # both [bs, gen_len, top_k]
                            for b in range(bs):
                                pos = completion_transfer[b].nonzero(as_tuple=True)[0]
                                if len(pos) > 0:
                                    commit_softmax_values[b, pos] = topk_vals[b, pos]
                                    commit_softmax_indices[b, pos] = topk_idx[b, pos]
                                    commit_steps[b, pos] = global_step
                                    # Exact log-prob of committed token under rollout softmax.
                                    # x0_completion[b, pos] holds the Gumbel-argmax token id
                                    # at each committed completion position.
                                    commit_old_logp[b, pos] = completion_log_softmax[
                                        b, pos, x0_completion[b, pos]
                                    ]
                            del topk_vals, topk_idx

                        del logits, completion_logits, completion_softmax, completion_log_softmax
                        del completion_transfer

                        # Update x with sampled tokens at transfer_index positions
                        # then go to next step of diffusion process
                        x[transfer_index] = x0[transfer_index]
                        del x0, x0_completion, x0_p, confidence, transfer_index

                    # Save token-id state AFTER this denoising step
                    trajectory_states.append(x.clone())
                    global_step += 1

            # Stack to [T+1, bs, seq_len]
            trajectory_states = torch.stack(trajectory_states, dim=0)

            return x, trajectory_states, commit_softmax_values, commit_softmax_indices, commit_steps, commit_old_logp

    # ------------------------------------------------------------------
    # Override _generate_and_score_completions to use new generate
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
            all_final_ids = []
            all_traj_states = []
            all_commit_vals = []
            all_commit_idx = []
            all_commit_steps = []
            all_commit_old_logp = []

            # Generation needs no gradients
            # Caching requires ? MB.
            with torch.no_grad():
                for i in range(0, prompt_ids.size(0), generation_batch_size):
                    end_i = min(i + generation_batch_size, prompt_ids.size(0))
                    batch_prompt_ids = prompt_ids[i:end_i]

                    final_ids, traj_states, c_vals, c_idx, c_steps, c_old_logp = self.generate_with_trajectory(
                        model=unwrapped_model,
                        prompt=batch_prompt_ids,
                        steps=steps,
                        gen_length=gen_length,
                        block_length=block_length,
                        temperature=temperature,
                        cfg_scale=cfg_scale,
                        remasking=self.args.remasking,
                        mask_id=self.args.mask_id,
                        top_k_cache=self.sd_top_k_cache,
                    )
                    all_final_ids.append(final_ids)           # [bs_i, seq_len]
                    all_traj_states.append(traj_states)       # [T+1, bs_i, seq_len]
                    all_commit_vals.append(c_vals)            # [bs_i, gen_len, top_k]
                    all_commit_idx.append(c_idx)              # [bs_i, gen_len, top_k]
                    all_commit_steps.append(c_steps)          # [bs_i, gen_len]
                    all_commit_old_logp.append(c_old_logp)   # [bs_i, gen_len]

                    del batch_prompt_ids
                    torch.cuda.empty_cache()

        prompt_completion_ids = torch.cat(all_final_ids, dim=0)   # [bs, seq_len]

        # Trajectory: cat along batch dim for each time step
        # all_traj_states[i] has shape [T+1, bs_i, seq_len]; cat on dim=1
        trajectory_states = torch.cat(all_traj_states, dim=1)       # [T+1, bs, seq_len]
        commit_softmax_values = torch.cat(all_commit_vals, dim=0)  # [bs, gen_len, top_k]
        commit_softmax_indices = torch.cat(all_commit_idx, dim=0)  # [bs, gen_len, top_k]
        commit_steps = torch.cat(all_commit_steps, dim=0)          # [bs, gen_len]
        commit_old_logp = torch.cat(all_commit_old_logp, dim=0)    # [bs, gen_len]

        # ---------- Extract completions ----------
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
            if isinstance(reward_func, nn.Module):
                reward_func_name = f"reward {reward_func.config._name_or_path.split('/')[-1]}"
            else:
                reward_func_name = reward_func.__name__
            with profiling_context(self, reward_func_name):
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                if reward_func_name == "coding_reward_func":
                    reward_kwargs["cwd_path"] = os.path.join(
                        self.args.output_dir, "execution_files"
                    )
                output_reward_func = reward_func(
                    prompts=prompts,
                    completions=completions,
                    step=self._step,
                    run_name=self.args.output_dir,
                    **reward_kwargs,
                )
                output_reward_func = [
                    r if r is not None else torch.nan for r in output_reward_func
                ]
                rewards_per_func[:, i] = torch.tensor(
                    output_reward_func, dtype=torch.float32, device=device
                )

        rewards_per_func = gather(rewards_per_func)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        # ---------- Correctness-only reward for distillation weighting ----------
        # Find the correctness reward function (binary 0/1). If none has "correctness"
        # in its name (e.g. single-reward tasks like countdown/sudoku), fall back to
        # the composite reward as it is already purely correctness.
        correctness_idx = None
        for i, rf in enumerate(self.reward_funcs):
            fname = rf.__name__ if not isinstance(rf, nn.Module) else rf.config._name_or_path
            if "correctness" in fname:
                correctness_idx = i
                break
        if correctness_idx is not None:
            correctness_rewards = rewards_per_func[:, correctness_idx]
        else:
            correctness_rewards = rewards  # single-reward task, already correctness

        # For logging only
        std_grouped = rewards.view(-1, self.num_generations).std(dim=1)
        std_grouped = std_grouped.repeat_interleave(self.num_generations, dim=0)
        zero_std_count = (std_grouped < 1e-6).sum().item()
        zero_std_ratio = zero_std_count / std_grouped.size(0) if std_grouped.size(0) > 0 else 0.0

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        correctness_rewards = correctness_rewards[process_slice]  # [bs] binary, for SD gating

        # ---------- Logging (uses full gathered rewards before slicing) ----------
        mode = "eval" if self.control.should_evaluate else "train"
        completion_length = (
            self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        )
        self._metrics[mode]["completion_length"].append(completion_length)
        self._metrics[mode]["zero_std_ratio"].append(zero_std_ratio)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                fname = reward_func.config._name_or_path.split("/")[-1]
            else:
                fname = reward_func.__name__
            self._metrics[mode][f"rewards/{fname}"].append(
                torch.nanmean(rewards_per_func[:, i]).item()
            )
        self._metrics[mode]["reward"].append(rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped.mean().item())

        # Slice rewards to this process after logging (wandb table uses full rewards above)
        rewards = rewards[process_slice]  # [bs] composite, for PG advantages

        if self.log_completions and self.state.global_step % self.args.logging_steps == 0:
            prompts_to_log = gather_object(prompts_text)
            completions_to_log = gather_object(completions_text)
            if self.accelerator.is_main_process:
                if is_rich_available():
                    print_prompt_completions_sample(
                        prompts_to_log,
                        completions_to_log,
                        rewards.tolist(),
                        self.state.global_step,
                    )
                if (
                    self.args.report_to
                    and "wandb" in self.args.report_to
                    and wandb.run is not None
                ):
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
            "rewards": rewards,                                  # [bs] composite, for PG advantages
            "correctness_rewards": correctness_rewards,          # [bs] binary, for SD gating
            # Trajectory data for self-distillation + PG
            "trajectory_states": trajectory_states,              # [T+1, bs, seq_len]
            "commit_softmax_values": commit_softmax_values,      # [bs, gen_len, top_k]
            "commit_softmax_indices": commit_softmax_indices,    # [bs, gen_len, top_k]
            "commit_steps": commit_steps,                        # [bs, gen_len]
            "commit_old_logp": commit_old_logp,                  # [bs, gen_len]
        }

    # ------------------------------------------------------------------
    # Self-distillation loss (MC variant)
    # ------------------------------------------------------------------

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Joint FCL policy-gradient + self-distillation loss (MC variant).

        One gradient-enabled forward per batch item at sampled step t_b.
        Positions split by commit_steps relative to t_b:
          s_i == t_b  →  PG loss  (PPO-clipped importance ratio, advantage-weighted)
          s_i >  t_b  →  SD loss  (KL student‖teacher, correctness-gated)
          s_i <  t_b  →  no gradient (already committed before this step)

        PG loss is multiplied by T so the MC estimator is unbiased w.r.t. the
        full sum over all commit steps (the FCL sequence log-likelihood).
        """
        if return_outputs:
            raise ValueError("SelfDistillTrainer does not support returning outputs")

        prompt_ids          = inputs["prompt_ids"]           # [bs, prompt_len]
        completion_ids      = inputs["completion_ids"]       # [bs, gen_len]
        completion_mask     = inputs["completion_mask"]      # [bs, gen_len]
        rewards             = inputs["rewards"]              # [bs] composite, for advantages
        correctness_rewards = inputs["correctness_rewards"]  # [bs] binary, for SD gating

        trajectory_states      = inputs["trajectory_states"]       # [T+1, bs, seq_len]
        commit_softmax_values  = inputs["commit_softmax_values"]   # [bs, gen_len, top_k]
        commit_softmax_indices = inputs["commit_softmax_indices"]  # [bs, gen_len, top_k]
        commit_steps           = inputs["commit_steps"]            # [bs, gen_len]
        commit_old_logp        = inputs["commit_old_logp"]         # [bs, gen_len]

        T = trajectory_states.shape[0] - 1
        bs, gen_len = commit_steps.shape
        prompt_len = prompt_ids.shape[1]
        device = prompt_ids.device

        block_length    = self.args.block_length
        num_blocks      = max(1, gen_len // block_length)
        steps_per_block = max(1, T // num_blocks)

        # GRPO group-relative advantages, normalised by within-group std.
        # clamp(min=1e-4) guards against NaN when all rewards in a group are equal.
        mean_grouped = (
            rewards.view(-1, self.num_generations)
            .mean(dim=1)
            .repeat_interleave(self.num_generations)
        )
        std_grouped = (
            rewards.view(-1, self.num_generations)
            .std(dim=1)
            .clamp(min=1e-4)
            .repeat_interleave(self.num_generations)
        )
        advantages = (rewards - mean_grouped) / std_grouped  # [bs]

        if self.sd_use_mc:
            t_sampled = torch.randint(0, T, (bs,), device=device)
            pg_loss, sd_loss = self._compute_joint_loss_at_step(
                model, trajectory_states,
                commit_softmax_values, commit_softmax_indices,
                commit_steps, completion_ids, completion_mask,
                correctness_rewards, commit_old_logp, advantages,
                prompt_len, t_sampled, steps_per_block, block_length,
            )
            # T scaling: each MC sample covers ~G/T PG positions on average.
            # Multiplying by T makes the expectation equal the full per-position sum,
            # so pg_lambda is independent of T and comparable to sd_lambda in scale.
            loss = self.pg_lambda * T * pg_loss + self.sd_lambda * sd_loss
        else:
            # Full sum over all steps — O(T) forwards (ablation only).
            total_pg = torch.tensor(0.0, device=device, requires_grad=True)
            total_sd = torch.tensor(0.0, device=device, requires_grad=True)
            for t_val in range(T):
                t_vec = torch.full((bs,), t_val, dtype=torch.long, device=device)
                pg_l, sd_l = self._compute_joint_loss_at_step(
                    model, trajectory_states,
                    commit_softmax_values, commit_softmax_indices,
                    commit_steps, completion_ids, completion_mask,
                    correctness_rewards, commit_old_logp, advantages,
                    prompt_len, t_vec, steps_per_block, block_length,
                )
                total_pg = total_pg + pg_l
                total_sd = total_sd + sd_l
            pg_loss = total_pg / T
            sd_loss = total_sd / T
            loss = self.pg_lambda * total_pg + self.sd_lambda * total_sd

        mode = "eval" if self.control.should_evaluate else "train"
        # self._metrics[mode].setdefault("loss/pg", []).append(
        #     self.accelerator.gather_for_metrics(pg_loss.detach()).mean().item()
        # )
        # self._metrics[mode].setdefault("loss/sd", []).append(
        #     self.accelerator.gather_for_metrics(sd_loss.detach()).mean().item()
        # )

        self._metrics[mode].setdefault("advantage_mean", []).append(
            self.accelerator.gather_for_metrics(advantages.detach()).mean().item()
        )
        self._metrics[mode].setdefault("loss/pg", []).append(
            self.accelerator.gather_for_metrics((self.pg_lambda * T * pg_loss).detach()).mean().item()
        )
        self._metrics[mode].setdefault("loss/sd", []).append(
            self.accelerator.gather_for_metrics((self.sd_lambda * sd_loss).detach()).mean().item()
        )

        return loss

    def _compute_joint_loss_at_step(
        self,
        model,
        trajectory_states,       # [T+1, bs, seq_len]
        commit_softmax_values,   # [bs, gen_len, top_k]
        commit_softmax_indices,  # [bs, gen_len, top_k]
        commit_steps,            # [bs, gen_len]
        completion_ids,          # [bs, gen_len]
        completion_mask,         # [bs, gen_len]
        correctness_rewards,     # [bs]
        commit_old_logp,         # [bs, gen_len]
        advantages,              # [bs]
        prompt_len: int,
        t: torch.Tensor,         # [bs] per-sample step index
        steps_per_block: int,
        block_length: int,
    ):
        """
        Single gradient-enabled forward at trajectory_states[t_b, b].
        Returns (pg_loss, sd_loss) computed from that one forward.

        pg_mask  = positions committed AT step t  (s_i == t_b)
        sd_mask  = positions still masked at step t  (s_i > t_b), same block, has teacher
        """
        device = trajectory_states.device
        bs, gen_len = commit_steps.shape

        state = trajectory_states[t, torch.arange(bs, device=device)]  # [bs, seq_len]
        logits = model(state).logits                                     # [bs, seq_len, V]
        
        # completion_logits = logits[:, prompt_len:, :].float()            # [bs, gen_len, V]
        # new_log_softmax = F.log_softmax(completion_logits, dim=-1)       # [bs, gen_len, V]

        completion_logits = logits[:, prompt_len:, :].to(torch.float32) # for numerical stability in softmax, especially when using fp16 precision
        new_log_softmax = F.log_softmax(completion_logits, dim=-1)


        t_block   = t // steps_per_block                                          # [bs]
        pos_block = torch.arange(gen_len, device=device) // block_length          # [gen_len]
        same_block = (pos_block.unsqueeze(0) == t_block.unsqueeze(1))             # [bs, gen_len]

        # ------------------------------------------------------------------ PG loss
        # Positions committed at exactly this step: old log-prob was cached at rollout,
        # new log-prob comes from the current forward at the same context y^{t_b}.
        pg_mask = (commit_steps == t.unsqueeze(1)) & completion_mask.bool() & same_block

        if pg_mask.any():
            new_logp_token = new_log_softmax.gather(
                dim=-1, index=completion_ids.unsqueeze(-1)
            ).squeeze(-1)                                                # [bs, gen_len]

            # ratio = (new_logp_token - commit_old_logp).exp()            # [bs, gen_len]
            log_ratio = new_logp_token - commit_old_logp
            ratio = torch.exp(log_ratio)

            if self.state.global_step < 5:
                print(f"\n[Step {self.state.global_step}] Max Ratio: {ratio[pg_mask].max().item():.4f}, Min Ratio: {ratio[pg_mask].min().item():.4f}, Mean: {ratio[pg_mask].mean().item():.4f}")

            A     = advantages.unsqueeze(1)                             # [bs, 1] broadcast
            surr1 = ratio * A
            surr2 = ratio.clamp(1.0 - self.ppo_clip_range,
                                 1.0 + self.ppo_clip_range) * A
            pg_per = -torch.min(surr1, surr2)                           # [bs, gen_len]

            n_pg    = pg_mask.float().sum().clamp(min=1.0)
            pg_loss = (pg_per * pg_mask.float()).sum() / n_pg
        else:
            pg_loss = new_log_softmax.sum() * 0.0  # keep in graph for DDP

        # ------------------------------------------------------------------ SD loss
        # Positions still masked at t_b: student (at noisy state) learns from teacher
        # (commitment softmax at less noisy commit step).  Only correct rollouts.
        sd_mask = (
            (commit_steps > t.unsqueeze(1))
            & (commit_steps >= 0)
            & completion_mask.bool()
            & same_block
        )

        if sd_mask.any() and self.sd_lambda > 0.0:
            teacher_probs    = commit_softmax_values.float()             # [bs, gen_len, K]
            teacher_log_prob = teacher_probs.clamp(min=1e-10).log()     # [bs, gen_len, K]

            student_log_topk = new_log_softmax.gather(
                dim=-1, index=commit_softmax_indices
            )                                                            # [bs, gen_len, K]
            student_prob_topk = student_log_topk.exp()

            # KL(student ‖ teacher): mode-seeking, sharpens student toward teacher peak
            kl_per = (student_prob_topk * (student_log_topk - teacher_log_prob)).sum(-1)

            # Gate on correctness: distill only from rollouts the model got right
            kl_weighted = kl_per * correctness_rewards.float().unsqueeze(1)

            n_sd    = (sd_mask & correctness_rewards.bool().unsqueeze(1)).float().sum().clamp(min=1.0)
            sd_loss = (kl_weighted * sd_mask.float()).sum() / n_sd
        else:
            sd_loss = new_log_softmax.sum() * 0.0  # keep in graph for DDP

        return pg_loss, sd_loss

    def _sd_loss_at_step(
        self,
        model,
        trajectory_states,      # [T+1, bs, seq_len]
        commit_softmax_values,  # [bs, gen_len, top_k]
        commit_softmax_indices, # [bs, gen_len, top_k]
        commit_steps,           # [bs, gen_len]
        completion_mask,        # [bs, gen_len]
        correctness_rewards,    # [bs], binary 0/1
        prompt_len: int,
        t: torch.Tensor,        # [bs] — per-sample step index
        steps_per_block: int,   # steps allocated per block
        block_length: int,      # tokens per block
    ) -> torch.Tensor:
        """
        Compute the self-distillation KL loss for per-sample sampled steps t.

        trajectory_states[t[b], b] is the state y^{t+1} in paper notation — the state
        BEFORE denoising step t[b] runs (i.e. position i is still masked if commit_steps[b,i] > t[b]).

        Valid positions: still masked at this step, teacher exists, AND in the same block as t.
        Cross-block distillation is excluded because when t is in block k, positions in block k+1+
        are all-MASK in trajectory_states[t], so the student context (no info about future blocks)
        is severely mismatched from the teacher context (all prior blocks fully committed).

          valid_mask[b, i] = (commit_steps[b, i] > t[b])
                             & (commit_steps[b, i] >= 0)
                             & completion_mask[b, i]
                             & (block(i) == block(t[b]))
        """
        device = trajectory_states.device
        bs, gen_len = commit_steps.shape

        # Gather per-sample state: state[b] = trajectory_states[t[b], b]
        state = trajectory_states[t, torch.arange(bs, device=device)]  # [bs, seq_len]

        # Forward with gradients
        logits = model(state).logits  # [bs, seq_len, vocab]
        completion_logits = logits[:, prompt_len:, :].float()  # [bs, gen_len, vocab]
        student_log_softmax = F.log_softmax(completion_logits, dim=-1)  # [bs, gen_len, vocab]

        # Which block does each sampled step t belong to?
        t_block = t // steps_per_block  # [bs]

        # Which block does each completion position belong to?
        pos_block = torch.arange(gen_len, device=device) // block_length  # [gen_len]

        # Restrict to positions in the same block as t: avoids cross-block context mismatch
        same_block = (pos_block.unsqueeze(0) == t_block.unsqueeze(1))  # [bs, gen_len]

        # Valid positions: masked at this step, teacher available, same block as t
        valid_mask = (
            (commit_steps > t.unsqueeze(1))  # [bs,1] broadcast: still masked at t[b]
            & (commit_steps >= 0)            # teacher exists (was committed at some step)
            & completion_mask.bool()         # within actual completion length
            & same_block                     # same block as sampled step t
        )  # [bs, gen_len]

        if not valid_mask.any():
            # Must stay in the computation graph so DDP can all-reduce zero gradients.
            # A disconnected tensor here causes one rank to skip backward while the
            # other computes real gradients, hanging the NCCL ALLREDUCE indefinitely.
            return student_log_softmax.sum() * 0.0

        # --- KL(student || teacher) using top-K teacher approximation ---
        # True KL(p_s || p_t) = sum_v p_s(v) * (log p_s(v) - log p_t(v))
        # Approximation: sum only over teacher's top-K support.
        # Error comes from positions where p_t is negligible (outside top-K)
        # but p_s has mass — acceptable when student tracks teacher during training.
        teacher_probs = commit_softmax_values.float()                       # [bs, gen_len, top_k]
        teacher_log_probs = torch.log(teacher_probs.clamp(min=1e-10))       # [bs, gen_len, top_k]

        # Gather student log-probs at teacher's top-K token positions
        student_log_probs_topk = torch.gather(
            student_log_softmax,              # [bs, gen_len, vocab]
            dim=-1,
            index=commit_softmax_indices,     # [bs, gen_len, top_k]
        )  # [bs, gen_len, top_k]

        # Weight by student probs (not teacher probs) — this is KL(student || teacher)
        student_probs_topk = student_log_probs_topk.exp()               # [bs, gen_len, top_k]
        kl_per_position = (
            student_probs_topk * (student_log_probs_topk - teacher_log_probs)
        ).sum(dim=-1)  # [bs, gen_len]

        # --- Raw correctness weighting ---
        # Only distill from rollouts the model got correct (reward=2); ignore wrong ones (reward=0).
        kl_weighted = kl_per_position * correctness_rewards.float().unsqueeze(1)  # [bs, gen_len]

        # Mask and normalize
        kl_masked = kl_weighted * valid_mask.float()
        num_valid = (valid_mask & correctness_rewards.bool().unsqueeze(1)).float().sum().clamp(min=1.0)
        loss = kl_masked.sum() / num_valid

        return loss
