"""
Offline wiring check for the LLM arbiter: runs all three arbiter modes on one seed with a STUB
LLM that answers NO_ACTION for every cluster. Verifies that prompts load, reports build for every
window, the response is parsed, and exactly 10 calls are made per run. No credentials, no cost.
Results are NOT written anywhere.

  python scripts/smoke_test_offline.py --dataset news --seed 42
"""
import argparse
import json
import re

import _bootstrap
from lifecycle import config as cf
from lifecycle import io, runner


class StubLLM:
    def __init__(self):
        self.call_count = 0
        self.prompt_chars = []

    def invoke_json(self, prompt):
        assert "{cluster_report}" not in prompt, "report placeholder was not filled"
        self.call_count += 1
        self.prompt_chars.append(len(prompt))
        ids = sorted({int(x) for x in re.findall(r"^### Cluster (\d+)", prompt, flags=re.M)})
        return [{"cluster_id": i, "action": "NO_ACTION", "reasoning": "stub"} for i in ids]

    @property
    def stats(self):
        return {"calls": self.call_count, "model": "stub", "input_tokens": 0, "output_tokens": 0}


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--dataset", choices=cf.DATASETS, default="mooc")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    _bootstrap.apply_roots(args)

    sd = io.load_seed(args.dataset, args.seed)
    expected_calls = cf.NUM_WINDOWS - cf.ARBITER_WARMUP_WINDOWS
    for method in cf.LLM_METHODS:
        stub = StubLLM()
        res = runner.run_method(method, args.dataset, sd, llm_client=stub)
        assert stub.call_count == expected_calls, (method, stub.call_count)
        assert res["decision_log"] == [], "stub said NO_ACTION, yet actions were executed"
        print(json.dumps({"method": method, "calls": stub.call_count,
                          "mean_prompt_chars": round(sum(stub.prompt_chars) / len(stub.prompt_chars)),
                          "restraint": runner.evaluate_restraint([], sd.gt_full)["restraint"]}))
    print("SMOKE TEST PASSED")
