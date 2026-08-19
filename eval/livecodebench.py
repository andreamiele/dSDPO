import json
import os
import warnings

import numpy as np

from gsm8k import GSM8KDataset
from parsers import Parser, run_livecodebench_case

LIVECODEBENCH_SYSTEM_PROMPT = """You are an expert Python programmer. You will be given a competitive programming problem to solve.

Some problems give you a Python function signature to complete (a "starter code" block) -- if so, fill in that exact function/class and do not write your own I/O handling. Other problems give no starter code -- for those, write a full standalone program that reads all input from stdin and writes the answer to stdout (do not just test on the sample inputs shown in the statement).

Solve it step by step. Ensure you wrap the final program or function in a ```python``` block.

Respond in the following format:
<reasoning>
Your reasoning here
</reasoning>
<answer>
```python
Your code here
```
</answer>
"""

# Populated by eval/cache_livecodebench_subset.py (run once, from the login node, since compute
# nodes have no route to huggingface.co and the login node's ~10GB session cap OOMs on a full
# non-streaming load of release_v5's private test cases -- see that script's header for why).
_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset", "livecodebench_release_v5_subset.jsonl")


class LiveCodeBenchDataset(GSM8KDataset):
    def __init__(
        self,
        tokenizer,
        num_examples=0,
        add_reasoning=True,
        system_prompt=LIVECODEBENCH_SYSTEM_PROMPT,
        subsample=-1,
        output_dir=None,
    ):
        if num_examples > 0:
            warnings.warn("num_examples must be 0 for LiveCodeBench. Overriding num_examples to 0.")
        super().__init__(tokenizer, 0, add_reasoning, system_prompt, subsample, output_dir)

    def load_test_dataset(self):
        records = []
        with open(_CACHE_PATH) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        self.dataset = records

    def _build_question(self, problem):
        parts = [f"### Problem: {problem['question_title']}\n\n{problem['question_content']}\n"]
        if problem.get("starter_code") and problem["starter_code"].strip():
            parts.append(
                "### Format: complete this function signature exactly (the function/class name "
                "and arguments must match).\n```python\n" + problem["starter_code"] + "\n```\n"
            )
        else:
            parts.append(
                "### Format: no starter code -- write a full program that reads input via "
                "stdin (input()/sys.stdin) and prints the answer to stdout.\n"
            )
        return "\n".join(parts)

    @staticmethod
    def _input_output_json(problem):
        public = problem["public_test_cases"]
        private = problem["private_test_cases"]
        inputs = [t["input"] for t in public] + [t["input"] for t in private]
        outputs = [t["output"] for t in public] + [t["output"] for t in private]
        return json.dumps({"inputs": inputs, "outputs": outputs, "fn_name": problem.get("fn_name")})

    def __getitem__(self, idx):
        problem = self.dataset[self.subsample[idx].item()]
        question = self._build_question(problem)
        answer = self._input_output_json(problem)
        prompt = self.create_prompt(question)
        return prompt, question, answer

    def parse_answer_and_score(self, generated_texts, ground_truths, **kwargs):
        preds = []
        num_correct = 0
        for generated_text, input_output_json in zip(generated_texts, ground_truths):
            code = Parser.extract_answer_code(generated_text)
            preds.append(code)
            if code is None:
                continue
            if run_livecodebench_case(code, input_output_json, output_dir=self.output_dir):
                num_correct += 1
        return preds, num_correct, len(preds)
