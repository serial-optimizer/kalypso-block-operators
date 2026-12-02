"""A rule-based fake model that answers block prompts, with fault injection."""

import json
import re
import sys
from pathlib import Path

# Import the block package without importing vLLM (no GPU, no torch needed).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm" / "kalypso"))

from block.llm import FakeClient  # noqa: E402

ITEM = re.compile(r"^\[([A-Za-z]?\d+)\]\n(.*?)(?=\n\n\[[A-Za-z]?\d+\]\n|\Z)", re.S | re.M)


def _items(messages, header):
    found = {}
    for m in messages:
        if m["role"] != "user":
            continue
        c = m["content"]
        if header and header not in c:
            continue
        for lab, txt in ITEM.findall(c):
            found[lab] = txt.strip()
    return found


def truth(text):
    return "keep" in text.lower()


def mapped(text):
    return text.split()[0].upper()


def join_match(left, right):
    lw = set(re.findall(r"[a-z]+", left.lower()))
    return bool(lw & set(re.findall(r"[a-z]+", right.lower())) - {"row", "item", "the"})


class Faults:
    def __init__(self):
        self.drop_first = 0        # number of block calls that drop one label
        self.invent = 0
        self.truncate = 0
        self.garbage = 0
        self.duplicate_conflict = 0


def make_client(output_mode="guided", faults=None, delay=0.0):
    faults = faults or Faults()

    def responder(messages, max_tokens, schema):
        task = messages[-1]["content"]
        if "semantic filter" in task or "semantic map" in task:
            labels = re.search(r"(?:Decide for each of these rows|Apply the instruction to each of these rows): ([^.]*)\.", task).group(1)
            labels = [x.strip() for x in labels.split(",")]
            texts = _items(messages, None)
            is_filter = "semantic filter" in task
            ans = {lab: (truth(texts[lab]) if is_filter else mapped(texts[lab])) for lab in labels}
            if faults.garbage > 0:
                faults.garbage -= 1
                return "I am not sure what you mean."
            if faults.truncate > 0 and len(labels) > 1:
                faults.truncate -= 1
                if output_mode == "guided":
                    return json.dumps(ans)[: 8], "length"
                return f"{labels[0]}: TRUE", "length"
            if faults.drop_first > 0 and len(labels) > 1:
                faults.drop_first -= 1
                ans.pop(labels[0])
            if faults.invent > 0:
                faults.invent -= 1
                ans["99"] = True if is_filter else "X"
            if output_mode == "guided":
                body = json.dumps(ans)
                if faults.duplicate_conflict > 0 and len(labels) > 1 and is_filter:
                    faults.duplicate_conflict -= 1
                    lab = labels[-1]
                    body = body[:-1] + f', "{lab}": {json.dumps(not ans[lab])}' + "}"
                return body
            lines = [f"{k}: {('TRUE' if v else 'FALSE') if is_filter else v}" for k, v in ans.items()]
            return "\n".join(lines + ["END"])
        if "semantic join" in task:
            if "LEFT RECORDS" in messages[1]["content"]:
                lefts = _items([messages[1]], None)
                rights = _items([messages[2]], None)
                pairs = [[l, r] for l in lefts for r in rights if join_match(lefts[l], rights[r])]
                if faults.truncate > 0:
                    faults.truncate -= 1
                    return '{"pairs": [', "length"
                if output_mode == "guided":
                    return json.dumps({"pairs": pairs, "done": True})
                return "PAIRS: " + (", ".join(f"{a}-{b}" for a, b in pairs) or "NONE") + "\nEND"
            left = messages[1]["content"].split("\n", 1)[1]
            cands = _items([messages[2]], None)
            m = [int(k) for k, v in cands.items() if join_match(left, v)]
            if faults.truncate > 0 and len(cands) > 1:
                faults.truncate -= 1
                return '{"matches": [1', "length"
            if output_mode == "guided":
                return json.dumps({"matches": m, "done": True})
            return "MATCHES: " + (", ".join(map(str, m)) or "NONE") + "\nEND"
        # per-tuple fallback questions
        texts = _items(messages, None)
        if "Does the row satisfy" in task:
            return "TRUE" if truth(texts["1"]) else "FALSE"
        if "CANDIDATE:" in messages[2]["content"]:
            left = messages[1]["content"].split("\n", 1)[1]
            cand = messages[2]["content"].split("\n", 1)[1]
            return "TRUE" if join_match(left, cand) else "FALSE"
        return mapped(texts.get("1", "x"))

    return FakeClient(responder, delay=delay), faults
