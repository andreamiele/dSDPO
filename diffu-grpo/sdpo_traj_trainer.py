"""
SDPOTrajectoryTrainer: dLLM-trajectory SDPO for Masked Diffusion LMs.

Implements  L^{dLLM-trajectory}_{SDPO}  (SDPO_formulations.pdf, p.1):

    E_{y^{0:T} ~ sg[p_theta]} [ sum_t  sum_{l in M_t/U_t}
        KL( p_theta(. | x, y^t)_l  ||  sg[ p_theta(. | x, y^t, f)_l ] ) ]

Contrast with the *self*-trajectory variant (self_distill_trainer.py): there the
teacher is the rollout's OWN cached commitment softmax at position l's unmasking
time (no feedback, cached for free during rollout). Here the teacher is the SAME
policy re-forwarded on the SAME noisy state y^t but additionally conditioned on
feedback f -- so the teacher is genuinely better-informed than the student and can
inject information the rollout did not have, targeting the performance CEILING
rather than inference speed (research question R3 vs R2 in SDPO_formulations.pdf).

Feedback f (SDPO "without rich environment feedback", arXiv:2601.20802, Table 2):
    f = a CORRECT sibling rollout from the same GRPO group. The teacher prompt is
    the original question augmented with the correct sibling's solution; the teacher
    then re-evaluates the (failed) rollout's trajectory states under that context.
    No separate teacher model/checkpoint -- just one extra forward of p_theta on a
    feedback-augmented input.

Cost / memory:
    * Student forward (1, WITH grad) on y^t                  -> GRPO-equivalent grad memory.
    * Teacher forward (per group, NO grad) on [f, y^t]       -> cheap, stop-gradient target.
    NFE per inner step = 2 * T_tilde (matches SDPO_formulations.pdf NFE table).

Monte Carlo (MC) variant: sample one diffusion step t per rollout, one student forward
on trajectory_states[t], matching wd1 / GRPO NFE.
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

# Default feedback template (SDPO Table 2, "without rich feedback" reduction: only the
# correct-sibling solution, no environment output). Appended to the original user content
# BEFORE chat templating so it is formatted into the same turn as the question.
DEFAULT_FEEDBACK_TEMPLATE = (
    "\n\nA correct solution to the problem above is:\n{solution}\n\n"
    "Now solve the original question yourself."
)

# Honest-wording variant for reward functions that give partial credit (sudoku, countdown). The
# donor there is only the BEST rollout in its group (is_correct = reward > 0), not guaranteed to
# be fully correct -- DEFAULT_FEEDBACK_TEMPLATE's "A correct solution" framing would overclaim and
# could teach the student to imitate a wrong donor labeled as ground truth.
PARTIAL_CREDIT_FEEDBACK_TEMPLATE = (
    "\n\nHere is the best attempt at the problem above from another try (it may not be fully "
    "correct):\n{solution}\n\n"
    "Now solve the original question yourself."
)


class SDPOTrajectoryTrainer(GRPOTrainer):
    """
    dLLM-trajectory SDPO trainer (feedback-conditioned teacher).

    New arguments:
        sd_use_mc (bool): MC step sampling (default True). False => sum over all T (ablation).
        sd_divergence (str): 'kl' (reverse-KL KL(student||teacher)) or 'jsd' (symmetric/bounded).
        sd_jsd_beta (float): JSD mixing coefficient (0.5 = symmetric).
        sdpo_lambda (float): scale on the SD loss (reserved for combining with other terms).
        sdpo_feedback_template (str): template inserting the correct sibling solution as f;
            must contain '{solution}'.
        sdpo_max_feedback_tokens (int): truncate the donor solution to this many tokens (bounds
            teacher sequence length / memory).
        sdpo_dont_reprompt_on_self_success (bool): SDPO behaviour. True (default) => only FAILED
            rollouts are distilled (teacher==student for correct ones => no gradient). False =>
            all rollouts in a group with a donor are distilled.
        sdpo_position_set (str): which masked positions contribute. 'masked' (default, M_t: every
            position still masked at y^t -- dense, Eric's suggestion) or 'unmasked' (U_t: only the
            positions committed at this exact step -- the literal formula's inner set).
        sd_train_threshold (float): fast_dllm rollout confidence threshold (ignored otherwise).
        sdpo_donor_min_correctness_start (float): donor-eligibility threshold at global_step 0
            (default 0.0, i.e. any positive score qualifies early on).
        sdpo_donor_min_correctness_warmup_steps (int): number of optimizer steps over which the
            threshold linearly ramps from `_start` up to `sdpo_donor_min_correctness` (default 0 =
            no annealing, threshold fixed at `sdpo_donor_min_correctness` from the start). Useful
            for partial-credit tasks (sudoku/countdown) where a high static threshold has no donor
            early in training, starving SD training entirely.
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
        sdpo_feedback_template: str = DEFAULT_FEEDBACK_TEMPLATE,
        sdpo_max_feedback_tokens: int = 256,
        sdpo_dont_reprompt_on_self_success: bool = True,
        sdpo_position_set: str = "masked",
        sdpo_donor_min_correctness: float = 0.0,
        sdpo_donor_min_correctness_start: float = 0.0,
        sdpo_donor_min_correctness_warmup_steps: int = 0,
        sd_train_threshold: float = 0.9,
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
        if "{solution}" not in sdpo_feedback_template:
            raise ValueError("sdpo_feedback_template must contain '{solution}'")
        self.sdpo_feedback_template = sdpo_feedback_template
        self.sdpo_max_feedback_tokens = sdpo_max_feedback_tokens
        self.sdpo_dont_reprompt_on_self_success = sdpo_dont_reprompt_on_self_success
        if sdpo_position_set not in ("masked", "unmasked"):
            raise ValueError(
                f"sdpo_position_set must be 'masked' or 'unmasked', got {sdpo_position_set!r}"
            )
        self.sdpo_position_set = sdpo_position_set
        self.sdpo_donor_min_correctness = sdpo_donor_min_correctness
        self.sdpo_donor_min_correctness_start = sdpo_donor_min_correctness_start
        self.sdpo_donor_min_correctness_warmup_steps = sdpo_donor_min_correctness_warmup_steps
        self.sd_train_threshold = sd_train_threshold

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
                    torch.cuda.empty_cache()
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
            return x, trajectory_states, commit_steps, block_of_step

    # ------------------------------------------------------------------
    # Build the feedback-augmented teacher prompt ids for one group.
    # ------------------------------------------------------------------

    def _build_feedback_prompt_ids(self, base_prompt, donor_text, device):
        """base_prompt is the original chat 'prompt' (list of messages or string). Append the
        donor solution via the SDPO template into the last user turn, chat-template it, tokenize."""
        # Truncate the donor solution to bound teacher sequence length.
        donor_ids = self.processing_class(
            text=donor_text, add_special_tokens=False
        )["input_ids"]
        if len(donor_ids) > self.sdpo_max_feedback_tokens:
            donor_text = self.processing_class.decode(
                donor_ids[: self.sdpo_max_feedback_tokens], skip_special_tokens=True
            )

        feedback = self.sdpo_feedback_template.format(solution=donor_text)
        if isinstance(base_prompt, list):  # conversational: append to last user message
            new_messages = [dict(m) for m in base_prompt]
            new_messages[-1] = dict(new_messages[-1])
            new_messages[-1]["content"] = new_messages[-1]["content"] + feedback
            example = {"prompt": new_messages}
        else:  # plain-text prompt
            example = {"prompt": base_prompt + feedback}
        text = maybe_apply_chat_template(example, self.processing_class)["prompt"]
        ids = self.processing_class(
            text=text, return_tensors="pt", padding=False, add_special_tokens=False
        )["input_ids"][0].to(device)
        return ids

    # ------------------------------------------------------------------
    # Rollout + reward + teacher-prompt construction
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

        teacher_prompt_ids_per_group = [None] * num_groups
        group_has_donor = torch.zeros(num_groups, dtype=torch.bool, device=device)
        donor_min_correctness = self._current_donor_min_correctness()
        for g in range(num_groups):
            base = g * self.num_generations
            sl = slice(base, base + self.num_generations)
            correct_local = is_correct[sl].nonzero(as_tuple=True)[0]     # indices within group
            if correct_local.numel() == 0:
                continue  # no correct sibling -> no donor for this group
            # For partial-credit tasks (sudoku/countdown), require the donor to be "largely
            # correct" rather than merely correctness_rewards > 0 (e.g. solving 1/16 sudoku cells).
            # Default threshold 0.0 keeps binary-reward tasks (gsm8k/math) unaffected, since their
            # only positive value already clears any threshold > 0.
            above_threshold = correctness_rewards[sl][correct_local] >= donor_min_correctness
            if not above_threshold.any():
                continue  # no sibling clears the min-correctness bar -> no donor for this group
            correct_local = correct_local[above_threshold]
            # SDPO donor = the BEST eligible sibling: among those above the threshold, the one with
            # the highest COMPOSITE reward (correctness + format/int/xml/...), so the feedback f is
            # the cleanest, best-formatted exemplar rather than an arbitrary correct one.
            cand_composite = composite_rewards[sl][correct_local]
            donor_idx = base + correct_local[torch.argmax(cand_composite)].item()
            donor_text = completions_text[donor_idx]
            teacher_prompt_ids_per_group[g] = self._build_feedback_prompt_ids(
                prompts[base], donor_text, device
            )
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
            "is_failed": is_failed,                                     # [bs] bool
            "group_of_rollout": group_of_rollout,                       # [bs] long
            "group_has_donor": group_has_donor,                         # [num_groups] bool
            "teacher_prompt_ids_per_group": teacher_prompt_ids_per_group,  # list[LongTensor|None]
        }

    # ------------------------------------------------------------------
    # dLLM-trajectory SDPO loss
    # ------------------------------------------------------------------

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("SDPOTrajectoryTrainer does not support returning outputs")

        prompt_ids = inputs["prompt_ids"]
        completion_mask = inputs["completion_mask"]
        trajectory_states = inputs["trajectory_states"]            # [T+1, bs, seq_len]
        commit_steps = inputs["commit_steps"]                      # [bs, gen_len]
        block_of_step = inputs.get("block_of_step", None)          # [T] or None
        is_failed = inputs["is_failed"]                            # [bs]
        group_of_rollout = inputs["group_of_rollout"]              # [bs]
        group_has_donor = inputs["group_has_donor"]                # [num_groups]
        teacher_prompt_ids_per_group = inputs["teacher_prompt_ids_per_group"]

        T = trajectory_states.shape[0] - 1
        bs, gen_len = commit_steps.shape
        prompt_len = prompt_ids.shape[1]
        device = prompt_ids.device

        block_length = self.args.block_length
        num_blocks = max(1, gen_len // block_length)
        steps_per_block = max(1, T // num_blocks)

        if self.sd_use_mc:
            t_sampled = torch.randint(0, T, (bs,), device=device)
            loss = self._sd_loss_at_step(
                model, trajectory_states, commit_steps, completion_mask, prompt_len,
                t_sampled, steps_per_block, block_length, block_of_step,
                is_failed, group_of_rollout, group_has_donor, teacher_prompt_ids_per_group,
            )
        else:
            total = torch.tensor(0.0, device=device, requires_grad=True)
            for t_val in range(T):
                t_vec = torch.full((bs,), t_val, device=device)
                total = total + self._sd_loss_at_step(
                    model, trajectory_states, commit_steps, completion_mask, prompt_len,
                    t_vec, steps_per_block, block_length, block_of_step,
                    is_failed, group_of_rollout, group_has_donor, teacher_prompt_ids_per_group,
                )
            loss = total / T

        mode = "eval" if self.control.should_evaluate else "train"
        self._metrics[mode].setdefault("sdpo_loss", []).append(
            self.accelerator.gather_for_metrics(loss.detach()).mean().item()
        )
        return loss

    def _sd_loss_at_step(
        self,
        model,
        trajectory_states,      # [T+1, bs, seq_len]
        commit_steps,           # [bs, gen_len]
        completion_mask,        # [bs, gen_len]
        prompt_len: int,
        t: torch.Tensor,        # [bs]
        steps_per_block: int,
        block_length: int,
        block_of_step: torch.Tensor,
        is_failed: torch.Tensor,            # [bs]
        group_of_rollout: torch.Tensor,     # [bs]
        group_has_donor: torch.Tensor,      # [num_groups]
        teacher_prompt_ids_per_group: list,
    ) -> torch.Tensor:
        device = trajectory_states.device
        bs, gen_len = commit_steps.shape

        # Per-sample student state y^t and ONE grad forward (student, no feedback).
        state = trajectory_states[t, torch.arange(bs, device=device)]  # [bs, seq_len]
        student_logits = model(state).logits[:, prompt_len:, :].float()  # [bs, gen_len, V]

        # Which block does each sampled step / completion position belong to.
        if block_of_step is not None:
            t_block = block_of_step[t]
        else:
            t_block = t // steps_per_block
        pos_block = torch.arange(gen_len, device=device) // block_length  # [gen_len]
        same_block = pos_block.unsqueeze(0) == t_block.unsqueeze(1)        # [bs, gen_len]

        # Masked-at-y^t set. commit_steps[b,i] >= t[b]  <=>  position i still masked in
        # trajectory_states[t,b]. 'masked' = M_t (all still-masked, dense), 'unmasked' = U_t
        # (only positions committed at this exact step, the formula's literal inner set).
        if self.sdpo_position_set == "unmasked":
            masked_at_t = commit_steps == t.unsqueeze(1)
        else:
            masked_at_t = commit_steps >= t.unsqueeze(1)

        # Contribution gate: rollout's group must have a correct donor, and (SDPO
        # dont_reprompt_on_self_success) only failed rollouts are distilled.
        donor_ok = group_has_donor[group_of_rollout]                       # [bs]
        contrib = donor_ok & (is_failed if self.sdpo_dont_reprompt_on_self_success
                              else torch.ones_like(is_failed))             # [bs]

        valid_mask = (
            masked_at_t
            & (commit_steps >= 0)
            & completion_mask.bool()
            & same_block
            & contrib.unsqueeze(1)
        )  # [bs, gen_len]

        if not valid_mask.any():
            # Keep the student forward in the graph so DDP can all-reduce zero gradients.
            return student_logits.sum() * 0.0

        # ---------- Teacher forward(s), per group (feedback-conditioned, NO grad) ----------
        # Within a group all rollouts share the same teacher prompt -> uniform length, no padding.
        num_groups = group_has_donor.shape[0]
        student_valid_chunks, teacher_valid_chunks = [], []
        # The teacher is a stop-grad target, so it should be DETERMINISTIC. torch.no_grad()
        # disables autograd but NOT dropout (dropout follows module train/eval mode, and HF
        # Trainer runs compute_loss in train mode). Put the model in eval mode for the teacher
        # forwards so LoRA dropout does not inject noise into the target; restore afterwards.
        # (The student forward above stays in train mode, like the policy in GRPO.)
        was_training = model.training
        model.eval()
        try:
            for g in range(num_groups):
                if not group_has_donor[g]:
                    continue
                idx = (group_of_rollout == g).nonzero(as_tuple=True)[0]   # rollouts in this group
                grp_valid = valid_mask[idx]                              # [n_g, gen_len]
                if not grp_valid.any():
                    continue
                teacher_prompt = teacher_prompt_ids_per_group[g]          # [Lf]
                Lf = teacher_prompt.shape[0]
                completion_part = state[idx, prompt_len:]                 # [n_g, gen_len]
                teacher_seq = torch.cat(
                    [teacher_prompt.unsqueeze(0).expand(idx.shape[0], -1), completion_part], dim=1
                )  # [n_g, Lf + gen_len]
                with torch.no_grad():
                    with torch.amp.autocast('cuda', enabled=True):
                        teacher_logits = model(teacher_seq).logits[:, Lf:, :].float()  # [n_g, gen_len, V]
                student_valid_chunks.append(student_logits[idx][grp_valid])   # [n_g_valid, V] (grad)
                teacher_valid_chunks.append(teacher_logits[grp_valid])        # [n_g_valid, V] (no grad)
                del teacher_logits, teacher_seq
        finally:
            model.train(was_training)

        if len(student_valid_chunks) == 0:
            return student_logits.sum() * 0.0

        student_valid = torch.cat(student_valid_chunks, dim=0)   # [N, V]
        teacher_valid = torch.cat(teacher_valid_chunks, dim=0)   # [N, V]
        div = self._divergence(student_valid, teacher_valid)      # [N]
        return self.sdpo_lambda * div.mean()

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
