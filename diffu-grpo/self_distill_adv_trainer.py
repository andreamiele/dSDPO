"""
SelfDistillTrainer: Trajectory-Internal Self-Distillation for Masked Diffusion LMs.

Core idea:
  At each masked position i, the model's prediction becomes sharper as more context
  is committed along the reverse process. The "commitment softmax" p_i^com — the
  model's prediction at i right before it is unmasked — serves as a teacher for all
  earlier (noisier) predictions at the same position on the same trajectory.

  Only trajectories whose final output passes the verifier (positive correctness 
  reward) contribute to training. The teacher requires zero extra forwards beyond
  rollout: every p_i^com is a cached output of the rollout's forward pass.

Monte Carlo (MC) variant:
  Sample one diffusion step t per rollout. Run ONE gradient-enabled forward on
  trajectory_states[t], matching the NFE cost of wd1 / standard GRPO. Scale loss
  by T (the total number of steps) to preserve the unbiased expectation.
"""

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
from accelerate.utils import gather, gather_object, set_seed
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


class SelfDistillAdvTrainer(GRPOTrainer):
    """
    Self-Distillation Trainer for Masked Diffusion Language Models.

    Inherits directly from GRPOTrainer (TRL) and overrides generation and loss
    with a trajectory-internal KL distillation objective.

    New arguments (passed via DiffuGRPOConfig or sub-classed config):
        sd_top_k_cache (int): Top-K logits to cache for commitment softmax (default 32).
        sd_lambda (float): Weight on self-distillation loss relative to reward signal.
                           Set to 1.0 to use SD loss only (no PPO-clip term).
        sd_use_mc (bool): Use Monte Carlo step sampling (default True, recommended).
        neg_lambda (float): Weight on the negative GRPO log-prob loss for below-average
                            rollouts. Provides the missing repulsive signal: pushes down
                            the probability of token sequences that are below the group
                            mean reward. Set to 0.0 to disable (default 0.1).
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
        sd_use_mc: bool = True,
        neg_lambda: float = 0.1,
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
        self.sd_use_mc = sd_use_mc
        self.neg_lambda = neg_lambda

        if self.num_iterations > 1:
            warnings.warn(
                "SelfDistillTrainer: num_iterations > 1 is supported but each iteration "
                "re-samples a new MC step t, so the trajectory data is reused across iterations. "
                "Consider num_iterations=1 for cleaner semantics."
            )

    # ------------------------------------------------------------------
    # Helpers brought in from DiffuGRPOTrainer (diffusion-specific utils).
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

    def forward_process(self, batch, prompt_index, mask_id, seed=None):
        set_seed(seed)
        b, l = batch.shape
        t_p = torch.ones(b, device=batch.device) * self.args.p_mask_prompt

        random_matrix = torch.rand((b, l), device=batch.device)
        
        is_mask_prompt = prompt_index & (random_matrix < t_p.unsqueeze(1))
        is_mask_completion = ~prompt_index
        is_mask = is_mask_prompt | is_mask_completion
        
        noisy_batch = torch.where(is_mask, mask_id, batch)
        p_mask = torch.where(
            prompt_index,
            t_p.unsqueeze(1),
            torch.ones_like(t_p).unsqueeze(1),
        )
        return noisy_batch, p_mask

    def get_logits(self, model, batch, prompt_index, cfg_scale, mask_id):
        if cfg_scale > 0.0:
            assert len(prompt_index) == batch.shape[1]
            prompt_index = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_index] = mask_id
            batch = torch.cat([batch, un_batch])
        logits = model(batch).logits
        if cfg_scale > 0.0:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
        return logits

    def _get_per_token_logps(self, model, input_ids, logits_to_keep, mask_seeds):
        """Calculate per-token log probabilities (copied from DiffuGRPOTrainer)."""
        num_iterations, batch_size, seq_len = input_ids.size()
        device = input_ids.device
        
        # Verify mask_seeds length: one seed per iteration
        assert (
            len(mask_seeds) == num_iterations
        ), f"Expected mask_seeds length to be {num_iterations}, got {len(mask_seeds)}"

        prompt_length = seq_len - logits_to_keep
        prompt_index = torch.zeros(seq_len, dtype=torch.bool, device=device)
        prompt_index[:prompt_length] = True

        all_perturbed_seqs = []
        all_expanded_inputs = []
        for iter_idx, mask_seed in enumerate(mask_seeds):
            expanded_input = input_ids[iter_idx]
            perturbed_seq, _ = self.forward_process(
                expanded_input, prompt_index, self.args.mask_id, seed=mask_seed
            )
            all_perturbed_seqs.append(perturbed_seq)
            all_expanded_inputs.append(expanded_input)

        perturbed_seq = torch.cat(all_perturbed_seqs, dim=0)
        expanded_input = torch.cat(all_expanded_inputs, dim=0)

        logits = self.get_logits(
            model, perturbed_seq, prompt_index, self.args.cfg_scale, self.args.mask_id
        )

        completion_logits = logits[:, -logits_to_keep:, :]
        completion_targets = expanded_input[:, -logits_to_keep:]
        flat_logits = completion_logits.reshape(-1, completion_logits.size(-1))
        flat_targets = completion_targets.reshape(-1)
        loss = F.cross_entropy(flat_logits, flat_targets, reduction="none")

        completion_log_probs = -loss.view(num_iterations * batch_size, logits_to_keep)
        per_token_logps = completion_log_probs.view(num_iterations, batch_size, logits_to_keep)

        del perturbed_seq, logits, all_perturbed_seqs, all_expanded_inputs
        torch.cuda.empty_cache()
        return per_token_logps.to(torch.float32)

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
                        completion_logits = logits[:, prompt_len:, :].float()       # [bs, gen_len, V]
                        completion_softmax = F.softmax(completion_logits, dim=-1)   # [bs, gen_len, V]

                        # --- Sampling (identical to parent) ---
                        logits_with_noise = self.add_gumbel_noise(
                            logits, temperature=temperature, dtype=dtype
                        )                                                   # [bs, seq_len, V]
                        x0 = torch.argmax(logits_with_noise, dim=-1)        # [bs, seq_len]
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
                                    commit_softmax_values[b, pos] = topk_vals[b, pos]   # Cache top-K softmax values for these positions
                                    commit_softmax_indices[b, pos] = topk_idx[b, pos]   # Cache top-K indices for these positions
                                    commit_steps[b, pos] = global_step              # Cache the step at which these positions are committed 

                        # Update x with sampled tokens at transfer_index positions
                        # then go to next step of diffusion process
                        x[transfer_index] = x0[transfer_index]
                        del x0, confidence, transfer_index

                    # Save token-id state AFTER this denoising step
                    trajectory_states.append(x.clone())
                    global_step += 1

            # Stack to [T+1, bs, seq_len]
            trajectory_states = torch.stack(trajectory_states, dim=0)

            return x, trajectory_states, commit_softmax_values, commit_softmax_indices, commit_steps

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

            # Generation needs no gradients; the SD loss re-runs ONE forward with grad
            # in _sd_loss_at_step. Without no_grad here, PyTorch retains activations for
            # all T denoising steps (~T * 340 MB for 8B model).
            with torch.no_grad():
                for i in range(0, prompt_ids.size(0), generation_batch_size):
                    end_i = min(i + generation_batch_size, prompt_ids.size(0))
                    batch_prompt_ids = prompt_ids[i:end_i]

                    final_ids, traj_states, c_vals, c_idx, c_steps = self.generate_with_trajectory(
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
                    all_final_ids.append(final_ids)         # [bs_i, seq_len]
                    all_traj_states.append(traj_states)     # [T+1, bs_i, seq_len]
                    all_commit_vals.append(c_vals)          # [bs_i, gen_len, top_k]
                    all_commit_idx.append(c_idx)            # [bs_i, gen_len, top_k]
                    all_commit_steps.append(c_steps)        # [bs_i, gen_len]

                    del batch_prompt_ids
                    torch.cuda.empty_cache()

        prompt_completion_ids = torch.cat(all_final_ids, dim=0)   # [bs, seq_len]

        # Trajectory: cat along batch dim for each time step
        # all_traj_states[i] has shape [T+1, bs_i, seq_len]; cat on dim=1
        trajectory_states = torch.cat(all_traj_states, dim=1)     # [T+1, bs, seq_len]
        commit_softmax_values = torch.cat(all_commit_vals, dim=0)  # [bs, gen_len, top_k]
        commit_softmax_indices = torch.cat(all_commit_idx, dim=0)  # [bs, gen_len, top_k]
        commit_steps = torch.cat(all_commit_steps, dim=0)          # [bs, gen_len]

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

        # compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)

        # normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards  # [bs_global]

        # Gate: groups where at least one rollout is correct; prevents distilling bad teachers
        correct_grouped = correctness_rewards.view(-1, self.num_generations)
        group_has_correct = correct_grouped.any(dim=1).float()
        group_valid = group_has_correct.repeat_interleave(self.num_generations)  # [bs_global]

        # For logging only
        zero_std_count = (std_grouped_rewards < 1e-6).sum().item()
        zero_std_ratio = zero_std_count / std_grouped_rewards.size(0) if std_grouped_rewards.size(0) > 0 else 0.0

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]    # [bs]
        group_valid = group_valid[process_slice]  # [bs]

        # ---------- Logging ----------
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
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())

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

        # ---------- KL regularization: reference model log-probs ----------
        logits_to_keep = completion_ids.size(1)
        prompt_completion_ids_full = torch.cat([prompt_ids, completion_ids], dim=1)
        if getattr(self.args, "random_masking", True):
            kl_mask_seeds = torch.randint(0, 2**12, (self.num_iterations,), device=device).tolist()
        else:
            kl_mask_seeds = [42] * self.num_iterations

        ref_per_token_logps = None
        if self.beta != 0.0:
            # Expand to [num_iterations, bs, seq_len] and compute ref log-probs for all
            # iterations at once, using a distinct mask seed per iteration (matching
            # diffu_grpo_trainer behaviour so each inner update sees a different masking).
            pc_expanded = prompt_completion_ids_full.unsqueeze(0).expand(
                self.num_iterations, -1, -1
            )  # [num_iterations, bs, seq_len]
            with torch.no_grad():
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model, pc_expanded, logits_to_keep, kl_mask_seeds
                    )  # [num_iterations, bs, gen_len]

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,                           # [bs], group-normalised
            "group_valid": group_valid,                        # [bs], 1.0 if group has ≥1 correct rollout
            # Trajectory data for self-distillation
            "trajectory_states": trajectory_states,            # [T+1, bs, seq_len]
            "commit_softmax_values": commit_softmax_values,    # [bs, gen_len, top_k]
            "commit_softmax_indices": commit_softmax_indices,  # [bs, gen_len, top_k]
            "commit_steps": commit_steps,                      # [bs, gen_len]
            # KL regularization data
            "ref_per_token_logps": ref_per_token_logps,        # [num_iterations, bs, gen_len] or None
            "kl_mask_seeds": kl_mask_seeds,                    # list of length num_iterations
        }

    # ------------------------------------------------------------------
    # Self-distillation loss (MC variant)
    # ------------------------------------------------------------------

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Monte Carlo trajectory-internal self-distillation loss.

        For each rollout:
          1. Sample one diffusion step t_b ~ U{0, T-1} independently per sample.
          2. Run ONE gradient-enabled forward on trajectory_states[t_b, b] (the state
             BEFORE denoising step t, i.e. y^{t+1} in paper notation).
          3. For every completion position i that:
               - is still masked at trajectory_states[t]   (commit_steps[i] > t)
               - has a valid commitment teacher             (commit_steps[i] >= 0)
             compute KL(student_pred_i || sg[p_i^com]).
          4. Weight by raw correctness reward (2.0 correct, 0.0 wrong) and average.
             Only correct rollouts contribute to the distillation loss.

        Gradient signal is dense: at each sampled t, all still-masked positions
        of correct rollouts contribute, placing more signal on early decisions
        (many positions masked).
        """
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        prompt_ids = inputs["prompt_ids"]                          # [bs, prompt_len]
        completion_mask = inputs["completion_mask"]              # [bs, gen_len]
        advantages = inputs["advantages"]                        # [bs], group-normalised
        group_valid = inputs["group_valid"]                      # [bs], 1.0 if group has ≥1 correct

        trajectory_states = inputs["trajectory_states"]          # [T+1, bs, seq_len]
        commit_softmax_values = inputs["commit_softmax_values"]  # [bs, gen_len, top_k]
        commit_softmax_indices = inputs["commit_softmax_indices"]# [bs, gen_len, top_k]
        commit_steps = inputs["commit_steps"]                    # [bs, gen_len]

        T = trajectory_states.shape[0] - 1   # total number of denoising steps
        bs, gen_len = commit_steps.shape
        prompt_len = prompt_ids.shape[1]
        device = prompt_ids.device

        block_length = self.args.block_length
        num_blocks = max(1, gen_len // block_length)
        steps_per_block = max(1, T // num_blocks)

        # Positive SD weight: above-average rollouts in groups that have ≥1 correct rollout.
        sd_weight = F.relu(advantages) * group_valid   # [bs]
        # Negative weight: below-average rollouts — repulsive signal.
        neg_adv   = F.relu(-advantages) * group_valid  # [bs]

        # --- Sample one t per sample for MC reduction (lower variance, same cost) ---
        if self.sd_use_mc:
            t_sampled = torch.randint(0, T, (bs,), device=device)  # [bs]
        else:
            # Full sum over all t (expensive, for ablation only)
            t_sampled = None

        if t_sampled is not None:
            loss = self._sd_loss_at_step(
                model, trajectory_states, commit_softmax_values, commit_softmax_indices,
                commit_steps, completion_mask, sd_weight, prompt_len, t_sampled,
                steps_per_block, block_length,
            )
            # MC correction: multiply by T to keep expectation unbiased
            # loss = loss * T

            # No T scaling: optimizing the mean per-step KL (E_t[loss_t]) rather than
            # the sum. Both have identical gradient direction; the mean is numerically
            # stable and lr-tunable without T-dependent blowup (T can be 128+).
        else:
            # Sum over all steps (no MC) — O(T) forwards with gradients
            total_loss = torch.tensor(0.0, device=device, requires_grad=True)
            for t_val in range(T):
                t_vec = torch.full((bs,), t_val, device=device)
                total_loss = total_loss + self._sd_loss_at_step(
                    model, trajectory_states, commit_softmax_values, commit_softmax_indices,
                    commit_steps, completion_mask, sd_weight, prompt_len, t_vec,
                    steps_per_block, block_length,
                )
            # loss = total_loss
            loss = total_loss / T  # Average over steps to keep scale consistent

        sd_loss = loss  # capture before auxiliary terms are added

        # --- Shared per-token log-probs (one forward pass for both beta-KL and neg loss) ---
        completion_ids = inputs["completion_ids"]
        kl_mask_seeds = inputs["kl_mask_seeds"]
        iter_idx = self._step % self.num_iterations
        kl_mask_seed = kl_mask_seeds[iter_idx]

        need_logps = (self.beta != 0.0 and inputs.get("ref_per_token_logps") is not None) \
                     or (self.neg_lambda != 0.0 and neg_adv.any())
        per_token_logps = None
        if need_logps:
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            logits_to_keep = completion_ids.size(1)
            pc_expanded = prompt_completion_ids.unsqueeze(0)      # [1, bs, seq_len]
            per_token_logps = self._get_per_token_logps(
                model, pc_expanded, logits_to_keep, [kl_mask_seed]
            ).squeeze(0)  # [bs, gen_len]

        # --- KL regularization against reference model ---
        mean_kl = None
        if self.beta != 0.0 and per_token_logps is not None \
                and inputs.get("ref_per_token_logps") is not None:
            ref_per_token_logps = inputs["ref_per_token_logps"][iter_idx]  # [bs, gen_len]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps)
                - (ref_per_token_logps - per_token_logps)
                - 1
            )
            mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum()

        # --- Negative GRPO loss: push down log-prob of below-average rollouts ---
        # For a sample with neg_adv > 0, we add mean_log_pi * neg_adv to the loss.
        # mean_log_pi < 0; minimising this term drives log_pi more negative → probability
        # of the bad token sequence decreases. Symmetric counterpart to the SD loss.
        neg_loss = None
        if self.neg_lambda != 0.0 and per_token_logps is not None:
            per_sample_mean_logps = (
                (per_token_logps * completion_mask).sum(1)
                / completion_mask.sum(1).float().clamp(min=1.0)
            )  # [bs], ≤ 0
            num_neg = (neg_adv > 0).float().sum().clamp(min=1.0)
            # When neg_adv is all-zero (no below-average samples), neg_loss = 0 safely.
            neg_loss = (per_sample_mean_logps * neg_adv).sum() / num_neg

        loss = sd_loss
        if mean_kl is not None:
            loss = loss + self.beta * mean_kl
        if neg_loss is not None:
            loss = loss + self.neg_lambda * neg_loss

        # --- Logging ---
        # All gather_for_metrics calls must be reached unconditionally on every rank.
        # Conditional collectives (guarded by data-dependent checks like neg_adv.any())
        # cause NCCL ALLREDUCE deadlocks when ranks disagree on the branch taken.
        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode].setdefault("sd_loss", []).append(
            self.accelerator.gather_for_metrics(sd_loss.detach()).mean().item()
        )
        if mean_kl is not None:
            self._metrics[mode].setdefault("kl", []).append(
                self.accelerator.gather_for_metrics(mean_kl.detach()).mean().item()
            )
        if neg_loss is not None:
            self._metrics[mode].setdefault("neg_loss", []).append(
                self.accelerator.gather_for_metrics(neg_loss.detach()).mean().item()
            )

        return loss

    def _sd_loss_at_step(
        self,
        model,
        trajectory_states,      # [T+1, bs, seq_len]
        commit_softmax_values,  # [bs, gen_len, top_k]
        commit_softmax_indices, # [bs, gen_len, top_k]
        commit_steps,           # [bs, gen_len]
        completion_mask,        # [bs, gen_len]
        sd_weight,              # [bs], non-negative; relu(advantage) * group_valid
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

        # --- Advantage-weighted, per-sample normalization ---
        # Normalize each sample's KL by its own valid-position count (prevents short-answer
        # gradient bias), then weight by sd_weight (relu'd group advantage), then average
        # over contributing samples.
        per_sample_valid = valid_mask.float().sum(dim=1)                          # [bs]
        per_sample_mean_kl = (kl_per_position * valid_mask.float()).sum(dim=1) \
                             / per_sample_valid.clamp(min=1.0)                    # [bs]
        weighted_loss = per_sample_mean_kl * sd_weight                            # [bs]
        num_contributing = (sd_weight > 0).float().sum().clamp(min=1.0)
        loss = weighted_loss.sum() / num_contributing

        return loss
