"""Analytical block sizes from measured token statistics.

Uses the Qwen3-4B tokenizer on the experiment inputs and the actual block
prompts (vllm/kalypso/block/prompts.py) to measure p (fixed prompt tokens),
s (row tokens) and s_verdict, then computes:
  * the filter bound B* = floor((t - p) / (s + s_verdict))   (proposal eq. 4)
  * Trummer's optimal (b1, b2) for the ContractNLI join, unconstrained and
    with b1 = 1 (our 1 x j shape), for several output-cost weights.
Writes experiments/results/cost_model.json.
"""

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vllm" / "kalypso"))
sys.path.insert(0, str(HERE))

from transformers import AutoTokenizer  # noqa: E402

from block import prompts as P  # noqa: E402
from block.core import Block, Row  # noqa: E402
from block.kalypso_adapter import load_rows  # noqa: E402
from block.sizing import (TrummerInputs, filter_block_size, trummer_optimum,  # noqa: E402
                          trummer_optimum_fixed_b1)
import workloads  # noqa: E402

T = 32768
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")


def ntok(msgs):
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    return len(tok.encode(s, add_special_tokens=False))


def main():
    out = {}
    D = HERE / "data_built"
    # ---- MEDEC filter
    rows = load_rows(str(D / "medec" / "medec_n64_sel50.csv"))
    s_rows = [len(tok.encode(r.text, add_special_tokens=False)) for r in rows]
    empty = Block(rows=[Row(rid="x", text="")])
    p = ntok([P.system_msg(), P.rows_message(empty),
              {"role": "user", "content": P.filter_task(workloads.MEDEC_FILTER, ["1"], "guided")}])
    s = statistics.mean(s_rows) + 6  # "[k]\n" label and separators
    s_verdict = 9
    out["medec_filter"] = {"t": T, "p": p, "s": s, "s_verdict": s_verdict,
                           "B_star": filter_block_size(T, p, s, s_verdict),
                           "B_star_16k": filter_block_size(16384, p, s, s_verdict)}
    # ---- ContractNLI join
    left = load_rows(str(D / "cnli" / "contracts_n24"))
    right = load_rows(str(D / "cnli" / "hypotheses"))
    s1 = statistics.mean(len(tok.encode(r.text, add_special_tokens=False)) for r in left) + 6
    s2 = statistics.mean(len(tok.encode(r.text, add_special_tokens=False)) for r in right) + 6
    pj = ntok(P.join_1xj_messages("", [""], workloads.CNLI_JOIN, "guided"))
    gold = json.load((D / "cnli" / "labels_n24.json").open())["gold"]
    sigma = statistics.mean(v == "Entailment" for c in gold.values() for v in c.values())
    res = {"s1": s1, "s2": s2, "p": pj, "sigma": sigma, "n1": len(left), "n2": len(right), "t": T,
           "by_output_weight": {}}
    for c_out in (1.0, 4.0, 10.0):
        x = TrummerInputs(n1=len(left), n2=len(right), s1=s1, s2=s2, p=pj, sigma=sigma,
                          s_o=4.0, s_end=8.0, t=T, c_out=c_out)
        res["by_output_weight"][str(c_out)] = {
            "joint": trummer_optimum(x), "b1_eq_1": trummer_optimum_fixed_b1(x, 1),
            "cost_by_b2_at_b1_1": {b2: round(__import__("block.sizing", fromlist=["x"]).trummer_cost(x, 1, b2))
                                   for b2 in (1, 2, 4, 8, 17)},
            "cost_by_b1_at_b2_17": {b1: round(__import__("block.sizing", fromlist=["x"]).trummer_cost(x, b1, 17))
                                    for b1 in (1, 2, 4, 8)},
        }
    out["cnli_join"] = res
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(out, (HERE / "results" / "cost_model.json").open("w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
