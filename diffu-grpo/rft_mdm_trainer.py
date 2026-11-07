"""
RFTMDMTrainer: rejection-sampling fine-tuning (RFT) baseline for TSD.

Copy of self_distill_trainer.py with identical rollouts (Fast-dLLM), verifier rewards and
length-graded weights V(y^0); only the loss differs: the standard MDM loss (Eq. 2) on the
final rollout y^0 instead of trajectory self-distillation.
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
DEFAULT_TOP_K_CACHE = 32


class RFTMDMTrainer(GRPOTrainer):
    """
    RFT baseline trainer: same rollouts and weights as SelfDistillTrainer, MDM loss on y^0.

    Inherits directly from GRPOTrainer (TRL) and overrides generation and loss
    with a reward-weighted MDM loss (TSD-only sd_* arguments below are accepted but unused).

    New arguments (passed via DiffuGRPOConfig or sub-classed config):
        sd_top_k_cache (int): Top-K logits to cache for commitment softmax (default 32).
        sd_lambda (float): Weight on self-distillation loss relative to reward signal.
                           Set to 1.0 to use SD loss only (no PPO-clip term).
        sd_use_mc (bool): Use Monte Carlo step sampling (default True, recommended).
        sd_raw_rewards (bool): Self-distillation weight V(y^0). True (default) weights the KL
                           by the raw correctness reward {0, 2} (non-negative; only correct
                           rollouts contribute). False weights by signed group-relative
                           advantages (rewards - group mean), so below-average rollouts get an
                           anti-distillation gradient that counters entropy/length collapse.
        sd_divergence (str): 'kl' (default, reverse-KL KL(student||teacher), mode-seeking) or
                           'jsd' (generalized Jensen-Shannon, Agarwal et al. 2024; symmetric/
                           bounded). For 'jsd', sd_jsd_beta is SDPO's alpha coefficient.
        sd_jsd_beta (float): JSD mixing coefficient (default 0.5 = symmetric JSD).
        sd_teacher_reg (str): Teacher regularization (SDPO arXiv:2601.20802 §2.3, ported from
                           lasgroup/SDPO). 'none' (default) caches the raw self-teacher (original
                           behaviour). 'trust-region' caches, during generation, a teacher whose
                           logits are lerp(ref, student, sd_teacher_mix) = (1-mix)*p_init_logits
                           + mix*p_student_logits, with the frozen initial model (LoRA adapter
                           disabled). Keeps the teacher sharp and anchored to init so it cannot
                           drift with the student into collapse. One extra forward per gen step.
        sd_teacher_mix (float): Trust-region mixing coefficient (SDPO mix_coef, default 0.05).
                           Small => teacher ~ frozen init model; 1.0 => raw self-teacher.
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
        sd_raw_rewards: bool = True,
        sd_divergence: str = "kl",
        sd_jsd_beta: float = 0.5,
        sd_teacher_reg: str = "none",
        sd_teacher_mix: float = 0.05,
        sd_train_threshold: float = 0.9,
        sd_per_rollout_t: bool = False,
        sd_exclude_eos: bool = False,
        sd_include_padding: bool = False,
        sd_mc_samples: int = 1,
        sd_length_penalty: float = 0.0,
        sd_length_target: int = 160,
        sd_reward_weighting: bool = True,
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
        self.sd_raw_rewards = sd_raw_rewards
        if sd_divergence not in ("kl", "jsd"):
            raise ValueError(f"sd_divergence must be 'kl' or 'jsd', got {sd_divergence!r}")
        self.sd_divergence = sd_divergence
        self.sd_jsd_beta = sd_jsd_beta
        if sd_teacher_reg not in ("none", "trust-region"):
            raise ValueError(
                f"sd_teacher_reg must be 'none' or 'trust-region', got {sd_teacher_reg!r}"
            )
        self.sd_teacher_reg = sd_teacher_reg
        self.sd_teacher_mix = sd_teacher_mix

        # Confidence threshold for fast_dllm rollout decoding (args.remasking == "fast_dllm").
        self.sd_train_threshold = sd_train_threshold
        # Dream predicts token i+1 at position i; see _logits
        self.is_dream = getattr(model.config, "model_type", "").lower() == "dream"
        model_mask_id = getattr(model.config, "mask_token_id", None)
        if model_mask_id is not None and self.args.mask_id != model_mask_id:
            raise ValueError(f"model needs mask_id={model_mask_id}, got {self.args.mask_id}")

        """
        The following three flags control the SD loss's treatment of the rollout trajectory. 
        They are unused in most runs, can be deleted in the future, but are left here for ablation and diagnostics.
        """
        # Per-rollout valid-step t-sampling for the SD loss. Only active for fast_dllm (the
        # adaptive decoder whose rollout-speed variance causes the dilution). False => current
        # uniform t ~ U[0,T) (byte-identical to before); the dead-fraction diagnostic is logged
        # for fast_dllm runs regardless so the dilution is observable before flipping this on.
        self.sd_per_rollout_t = sd_per_rollout_t
        # Exclude the first-EOS position from the SD loss (completion_mask: < eos_idx instead of
        # <= eos_idx). The EOS prediction (after </answer>) is near-deterministic => a sharp,
        # consistent self-teacher; distilling it actively sharpens the model's stopping
        # distribution and collapses effective-length variance (L=256 rigidification). Excluding
        # it lets the base model's adaptive EOS prior survive. No-op when a row has no EOS.
        self.sd_exclude_eos = sd_exclude_eos
        # Include the post-EOS padding (pad/EOT) positions in the SD loss. False (default): the
        # loss spans only content + first EOS (padding masked). True: distill the WHOLE canvas.
        # Masking padding creates a length-ratcheting asymmetry -- a position is distilled toward
        # CONTENT when the rollout is long but gets NO gradient (masked) when the rollout is short
        # and that position is padding, so "write content here" is reinforced while "stop here" is
        # not, pushing length up. Only bites when canvas > natural answer (L>=256; harmless at
        # L=128 where the canvas is ~99% content). The completion_length METRIC stays up-to-EOS.
        self.sd_include_padding = sd_include_padding


        # Number of MC timestep draws t per gradient update, averaged in compute_loss. 
        # K=1 (default): one draw per update. 
        # K>1: K independent draws averaged into a lower-variance estimate of E_t[loss_t] at K SD-forward+backward passes/update. 
        # sd_mc_samples=1 + num_iterations>1 same trajectory reused, but different t each update, inner off-policy updates.
        # sd_mc_samples=4 + num_iterations=1 => 4 independent t draws per update, inner on-policy updates.
        self.sd_mc_samples = max(1, int(sd_mc_samples))

        # down-weighted rollouts longer than sd_length_target
        # Only active with sd_raw_rewards=true; 0.0 (default) is a no-op.
        self.sd_length_penalty = float(sd_length_penalty)
        self.sd_length_target = int(sd_length_target)

        # Ablation: drop the reward signal from the SD loss entirely. 
        # True (default): sd_weights is the raw-correctness/advantage V(y^0) as before. 
        # False: sd_weights is overridden to 1.0 for every rollout (including wrong rollouts) in compute_loss
        self.sd_reward_weighting = sd_reward_weighting

        if self.num_iterations > 1:
            warnings.warn(
                "RFTMDMTrainer: num_iterations > 1 is supported but each iteration "
                "re-samples a new MC step t, so the trajectory data is reused across iterations. "
                "Consider num_iterations=1 (optionally with sd_mc_samples>1 to keep the "
                "per-trajectory t-coverage) for cleaner on-policy semantics."
            )

    # ------------------------------------------------------------------
    # Helpers brought in from DiffuGRPOTrainer (diffusion-specific utils).
    # forward_process / _get_per_token_logps are NOT needed here.
    # ------------------------------------------------------------------

    def _logits(self, model, x):
        """Logits where position j predicts token j (shifts Dream's outputs)."""
        logits = model(x).logits
        if self.is_dream:
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits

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
        threshold=0.9,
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

        block_of_step: LongTensor [T]
            The block index active at each denoising step. For fixed-step decoding this
            equals step // steps_per_block, but for fast_dllm decoding the number of steps
            per block is data-dependent, so the SD loss must read the block from here rather
            than dividing. Shared across the batch (lockstep stepping).

        remasking:
            'low_confidence'/'random' -> fixed-step decoding (exactly steps_per_block steps
            per block, fixed #tokens committed per step). 'fast_dllm' -> confidence-threshold
            decoding: commit every masked position whose (sampled-token) confidence exceeds
            `threshold`, with a per-row argmax fallback so >=1 token commits each step; the
            number of steps per block is therefore variable.
        """
        if self.sd_teacher_reg == "trust-region" and cfg_scale > 0.0:
            raise NotImplementedError(
                "trust-region teacher is not implemented together with cfg_scale > 0."
            )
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
            block_of_step = []  # block index active at each denoising step (len == T)

            for num_block in range(num_blocks):
                start_idx = prompt_len + num_block * block_length
                end_idx = prompt_len + (num_block + 1) * block_length

                block_mask_index = x[:, start_idx:end_idx] == mask_id
                if remasking == "fast_dllm":
                    # Confidence-threshold decoding: the number of steps is data-dependent.
                    # Each step commits >=1 token per row (argmax fallback), so a block of
                    # block_length tokens is fully decoded in at most block_length steps.
                    num_transfer_tokens = None
                    max_block_steps = block_length
                else:
                    num_transfer_tokens = self.get_num_transfer_tokens(block_mask_index, steps_per_block)
                    max_block_steps = steps_per_block

                for i in range(max_block_steps):
                    torch.cuda.empty_cache()
                    mask_index = x == mask_id

                    with torch.amp.autocast('cuda', enabled=self.args.fp16):
                        # --- Forward pass (same as parent generate) ---
                        if cfg_scale > 0.0:
                            prompt_position = torch.arange(seq_len, device=device) < prompt_len
                            un_x = x.clone()
                            un_x[:, prompt_position] = mask_id
                            x_ = torch.cat([x, un_x], dim=0)
                            logits = self._logits(model, x_)
                            logits, un_logits = torch.chunk(logits, 2, dim=0)
                            logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                        else:
                            logits = self._logits(model, x)  # [bs, seq_len, V]

                        # Commitment softmax for completion positions (before committing)
                        # p_i^com = softmax(logits[:, prompt_len+i, :]) at this step
                        completion_logits = logits[:, prompt_len:, :].float()       # [bs, gen_len, V]
                        if self.sd_teacher_reg == "trust-region":
                            # SDPO trust-region teacher (arXiv:2601.20802 §2.3): 
                            #   teacher_logits = lerp(ref, student, mix) = (1-mix)*ref + mix*student
                            # One extra forward per step.
                            with self.accelerator.unwrap_model(model).disable_adapter():
                                ref_logits = self._logits(model, x)                        # [bs, seq_len, V]
                            teacher_logits = torch.lerp(
                                ref_logits[:, prompt_len:, :].float(),
                                completion_logits,
                                self.sd_teacher_mix,
                            )                                                       # [bs, gen_len, V]
                            completion_softmax = F.softmax(teacher_logits, dim=-1)  # regularized teacher
                            del ref_logits, teacher_logits
                        else:
                            completion_softmax = F.softmax(completion_logits, dim=-1)   # self-teacher

                        # --- Sampling ---
                        # use fp32 noise as in eval; bf16 distorts T>0 sampling
                        logits_with_noise = self.add_gumbel_noise(
                            logits[:, prompt_len:], temperature=temperature, dtype=torch.float32
                        )                                                   # [bs, gen_len, V]
                        if self.is_dream:
                            # Dream's lm_head is padded past the tokenizer (152064 vs 151667); those ids don't decode
                            logits_with_noise[..., len(self.processing_class):] = -np.inf
                        x0 = x.clone()
                        x0[:, prompt_len:] = torch.argmax(logits_with_noise, dim=-1)  # [bs, seq_len]
                        del logits_with_noise

                        if remasking in ("low_confidence", "fast_dllm"):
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

                        # Determine which tokens to transfer from x0 to x.
                        transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                        if remasking == "fast_dllm":
                            # Fast-dLLM: commit every masked position whose confidence exceeds `threshold`. 
                            # If a row has none above threshold but still has masked positions, commit its single highest-confidence one.
                            for j in range(bs):
                                conf_j = confidence[j]
                                above = conf_j > threshold
                                if above.any():
                                    transfer_index[j] = above
                                elif torch.isfinite(conf_j).any():
                                    transfer_index[j, torch.argmax(conf_j)] = True
                        else:
                            # Fixed-step low_confidence / random: commit the top-k most confident
                            # masked positions, with k = num_transfer_tokens[j, i].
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
                    block_of_step.append(num_block)
                    global_step += 1

                    # Fast-dLLM: stop early once every row has fully decoded this block.
                    if remasking == "fast_dllm" and not (x[:, start_idx:end_idx] == mask_id).any():
                        break

            # Stack to [T+1, bs, seq_len]
            trajectory_states = torch.stack(trajectory_states, dim=0)
            block_of_step = torch.tensor(block_of_step, dtype=torch.long, device=device)  # [T]

            return (
                x, trajectory_states, commit_softmax_values, commit_softmax_indices,
                commit_steps, block_of_step,
            )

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
            # fast_dllm uses a data-dependent denoising schedule shared across the batch
            # (block_of_step / commit_steps are per-step indices). Splitting the per-device
            # batch into multiple generation sub-batches would give them inconsistent
            # schedules that cannot be concatenated, so require a single sub-batch.
            if self.args.remasking == "fast_dllm" and prompt_ids.size(0) > generation_batch_size:
                raise ValueError(
                    "fast_dllm rollout decoding needs the whole per-device batch generated "
                    f"in one call (shared denoising schedule). Set generation_batch_size "
                    f">= per-device batch ({prompt_ids.size(0)}); got {generation_batch_size}."
                )
            all_final_ids = []
            all_traj_states = []
            all_commit_vals = []
            all_commit_idx = []
            all_commit_steps = []
            all_block_of_step = []

            # Generation needs no gradients; the MDM loss re-runs ONE forward with grad in _mdm_loss. 
            # Without no_grad here, PyTorch retains activations for all T denoising steps (~T * 340 MB for 8B model).
            with torch.no_grad():
                for i in range(0, prompt_ids.size(0), generation_batch_size):
                    end_i = min(i + generation_batch_size, prompt_ids.size(0))
                    batch_prompt_ids = prompt_ids[i:end_i]

                    final_ids, traj_states, c_vals, c_idx, c_steps, blk_of_step = (
                        self.generate_with_trajectory(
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
                            threshold=self.sd_train_threshold,
                        )
                    )
                    all_final_ids.append(final_ids)         # [bs_i, seq_len]
                    all_traj_states.append(traj_states)     # [T+1, bs_i, seq_len]
                    all_commit_vals.append(c_vals)          # [bs_i, gen_len, top_k]
                    all_commit_idx.append(c_idx)            # [bs_i, gen_len, top_k]
                    all_commit_steps.append(c_steps)        # [bs_i, gen_len]
                    all_block_of_step.append(blk_of_step)   # [T]

                    del batch_prompt_ids
                    torch.cuda.empty_cache()

        prompt_completion_ids = torch.cat(all_final_ids, dim=0)   # [bs, seq_len]

        # Trajectory: cat along batch dim for each time step
        # all_traj_states[i] has shape [T+1, bs_i, seq_len]; cat on dim=1
        trajectory_states = torch.cat(all_traj_states, dim=1)     # [T+1, bs, seq_len]
        commit_softmax_values = torch.cat(all_commit_vals, dim=0)  # [bs, gen_len, top_k]
        commit_softmax_indices = torch.cat(all_commit_idx, dim=0)  # [bs, gen_len, top_k]
        commit_steps = torch.cat(all_commit_steps, dim=0)          # [bs, gen_len]
        # block_of_step is shared across the batch (lockstep schedule). Fixed-step sub-batches
        # all share the same schedule; fast_dllm is single-sub-batch (guarded above). Take the
        # first; all_traj_states having been cat-able on dim=1 already implies equal T.
        block_of_step = all_block_of_step[0]                        # [T]

        # ---------- Extract completions ----------
        prompt_length = prompt_ids.size(1)
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]

        # Mask tokens after first EOS. sd_exclude_eos flips <= to < so the EOS position itself is
        # dropped from the loss (see __init__: avoids over-distilling the sharp EOS commitment).
        # When a row has no EOS, eos_idx == gen_length, so < and <= are identical there (no-op).
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        seq_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        if self.sd_exclude_eos:
            completion_mask = (seq_indices < eos_idx.unsqueeze(1)).int()
        else:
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

        # ---------- Group-relative advantages (reused from diffu_grpo_trainer.py) ----------
        # Mean-centred GRPO advantage (no std normalisation, matching diffu_grpo_trainer),
        # computed on the gathered composite reward so each group spans all generations of a
        # prompt. Used as the signed self-distillation weight V(y^0) when sd_raw_rewards=False.
        mean_grouped_rewards = (
            rewards.view(-1, self.num_generations)
            .mean(dim=1)
            .repeat_interleave(self.num_generations, dim=0)
        )
        advantages = rewards - mean_grouped_rewards  # [total_bs], signed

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
        correctness_rewards = correctness_rewards[process_slice]  # [bs]
        advantages = advantages[process_slice]  # [bs], signed

        # ---------- Length-graded SD weight ----------
        # Down-weight correct rollouts longer than sd_length_target: factor 1.0 up to the target,
        # then linear to (1 - sd_length_penalty) at the canvas cap, floored at 0. Penalty 0 = off.
        length_factor_mean = 1.0
        if getattr(self, "sd_length_penalty", 0.0) > 0.0 and self.sd_raw_rewards:
            gen_len = completion_mask.size(1)
            lengths = completion_mask.sum(dim=1).float()                      # [bs], up to first EOS
            target = float(self.sd_length_target)
            excess = (lengths - target).clamp(min=0.0)                        # [bs]
            denom = max(1.0, float(gen_len) - target)
            length_factor = (1.0 - self.sd_length_penalty * excess / denom).clamp(min=0.0)  # [bs]
            correctness_rewards = correctness_rewards * length_factor
            length_factor_mean = length_factor.mean().item()

        # ---------- Logging ----------
        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode].setdefault("sd_length_factor", []).append(length_factor_mean)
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

        # Mean NFE per rollout = last commit step + 1.
        nfe_per_rollout = commit_steps.max(dim=1).values.float() + 1.0          # [bs]
        mean_nfe = self.accelerator.gather_for_metrics(nfe_per_rollout).mean().item()
        self._metrics[mode].setdefault("nfe", []).append(mean_nfe)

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
            "correctness_rewards": correctness_rewards,         # [bs], raw correctness {0,2}
            "advantages": advantages,                           # [bs], signed group-relative
            # Trajectory data for self-distillation
            "trajectory_states": trajectory_states,            # [T+1, bs, seq_len]
            "commit_softmax_values": commit_softmax_values,    # [bs, gen_len, top_k]
            "commit_softmax_indices": commit_softmax_indices,  # [bs, gen_len, top_k]
            "commit_steps": commit_steps,                      # [bs, gen_len]
            "block_of_step": block_of_step,                    # [T]
        }

    # ------------------------------------------------------------------
    # RFT loss: reward-weighted MDM loss on the final rollout y^0
    # ------------------------------------------------------------------

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Reward-weighted MDM loss on y^0, averaged over sd_mc_samples mask draws."""
        if return_outputs:
            raise ValueError("RFTMDMTrainer does not support returning outputs")

        prompt_ids = inputs["prompt_ids"]                  # [bs, prompt_len]
        completion_ids = inputs["completion_ids"]          # [bs, gen_len]
        completion_mask = inputs["completion_mask"]        # [bs, gen_len]

        # Same weights as TSD: raw correctness x length factor, or signed advantages
        weights = inputs["correctness_rewards"] if self.sd_raw_rewards else inputs["advantages"]
        raw_rewards = self.sd_raw_rewards
        if not self.sd_reward_weighting:
            weights = torch.ones_like(weights)
            raw_rewards = False

        losses, policy_kls = [], []
        for _ in range(self.sd_mc_samples):
            loss_k, kl_k = self._mdm_loss(
                model, prompt_ids, completion_ids, completion_mask, weights, raw_rewards
            )
            losses.append(loss_k)
            policy_kls.append(kl_k)
        loss = torch.stack(losses).mean()
        policy_kl_mean = torch.stack(policy_kls).mean()

        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode].setdefault("mdm_loss", []).append(
            self.accelerator.gather_for_metrics(loss.detach()).mean().item()
        )
        self._metrics[mode].setdefault("sd_weight_mean", []).append(
            self.accelerator.gather_for_metrics(weights.detach().float()).mean().item()
        )
        self._metrics[mode].setdefault("sd_policy_kl", []).append(
            self.accelerator.gather_for_metrics(policy_kl_mean.detach()).mean().item()
        )
        return loss

    def _mdm_loss(self, model, prompt_ids, completion_ids, completion_mask, weights, raw_rewards):
        """One MC draw of the MDM loss + beta * KL(student || frozen init); returns (loss, raw KL)."""
        device = completion_ids.device
        bs, gen_len = completion_ids.shape
        prompt_len = prompt_ids.size(1)

        # Forward process: t ~ U(eps, 1), mask each completion token w.p. t
        eps = 1e-3
        t = (1 - eps) * torch.rand(bs, device=device) + eps                        # [bs]
        masked = torch.rand(bs, gen_len, device=device) < t.unsqueeze(1)           # [bs, gen_len]
        noisy = torch.where(masked, torch.full_like(completion_ids, self.args.mask_id), completion_ids)
        state = torch.cat([prompt_ids, noisy], dim=1)                              # [bs, seq_len]

        logits = self._logits(model, state)
        log_softmax = F.log_softmax(logits[:, prompt_len:, :].float(), dim=-1)     # [bs, gen_len, vocab]

        # Supervised span: up to first EOS (as TSD), or whole canvas with sd_include_padding
        in_completion = (
            torch.ones_like(completion_mask, dtype=torch.bool)
            if self.sd_include_padding else completion_mask.bool()
        )

        # beta * KL(student || frozen init) over masked positions, as in TSD
        policy_kl_contrib = log_softmax.sum() * 0.0  # zero, DDP-safe default
        policy_kl_raw = policy_kl_contrib.detach()
        if self.beta != 0.0:
            with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
                ref_logits = self._logits(model, state)
            ref_log_softmax = F.log_softmax(ref_logits[:, prompt_len:, :].float(), dim=-1)
            kl_per_position = (log_softmax.exp() * (log_softmax - ref_log_softmax)).sum(dim=-1)
            policy_mask = (masked & in_completion).float()
            policy_kl_mean = (kl_per_position * policy_mask).sum() / policy_mask.sum().clamp(min=1.0)
            policy_kl_contrib = policy_kl_contrib + self.beta * policy_kl_mean
            policy_kl_raw = policy_kl_mean.detach()

        # (1/t) * sum of masked-token NLL, normalized by supervised length per rollout
        nll = -log_softmax.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)    # [bs, gen_len]
        sup = (masked & in_completion).float()
        per_rollout = (nll * sup).sum(1) / t / in_completion.float().sum(1).clamp(min=1.0)  # [bs]

        # Weight by V(y^0); with raw rewards average over contributing rollouts only
        weighted = per_rollout * weights.float()
        if raw_rewards:
            n = (weights != 0).float().sum().clamp(min=1.0)
        else:
            n = torch.tensor(float(bs), device=device)
        loss = weighted.sum() / n

        return loss + policy_kl_contrib, policy_kl_raw
