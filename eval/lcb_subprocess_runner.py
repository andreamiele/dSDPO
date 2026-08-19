"""
Standalone driver invoked as its own OS process (see parsers.test_solution for the
same isolation pattern already used by MBPP/HumanEval in this repo):

    python lcb_subprocess_runner.py <input_json_path> <output_json_path>

<input_json_path> contains {"code": "...", "input_output": "...", "timeout": 6}.
Writes {"passed": bool, "results": [...], "metadata": {...}} to <output_json_path>.
Any crash/timeout of this process (caller enforces a wall-clock timeout via
subprocess.run) is treated as a failing submission by the caller.
"""

import json
import sys

from lcb_testing_util import run_test


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(in_path) as f:
        payload = json.load(f)

    code = payload["code"]
    timeout = payload.get("timeout", 6)
    sample = {"input_output": payload["input_output"]}

    try:
        results, metadata = run_test(sample, code, timeout=timeout)
        passed = len(results) > 0 and all(r is True for r in results)
    except Exception as e:
        results, metadata, passed = [], {"error_message": f"driver exception: {e!r}"}, False

    with open(out_path, "w") as f:
        json.dump({"passed": passed, "results": [r if isinstance(r, bool) else str(r) for r in results],
                    "metadata": metadata}, f)


if __name__ == "__main__":
    main()
