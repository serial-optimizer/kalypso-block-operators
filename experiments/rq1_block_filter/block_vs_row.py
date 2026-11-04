"""RQ1: when does evaluating a block of rows in one LLM call beat one request
per row, batched by vLLM?

One semantic filter ("does this review complain about poor service?") over 64
labeled restaurant reviews. Varies row length, instruction length and method:

  row-data-first    one request per row, row before instruction (Kalypso's layout)
  row-instr-first   one request per row, instruction first (shareable by the
                    prefix cache across rows)
  block-B           one request per B rows, instruction first, answers forced
                    into {"1": bool, ..., "B": bool} by a JSON schema

All requests of a run are sent at once. The prefix cache is reset before every
run. Needs a server started with:

  VLLM_SERVER_DEV_MODE=1 vllm serve meta-llama/Llama-3.2-3B-Instruct \
    --gpu-memory-utilization 0.5 --max-model-len 16384 --enable-prompt-tokens-details \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'

Usage: python block_vs_row.py [--reps 3] [--out results.csv]
"""
import argparse
import csv
import json
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "http://localhost:8000"
MODEL = "meta-llama/Llama-3.2-3B-Instruct"
SYSTEM = "You evaluate a condition on restaurant reviews. Judge each review independently."

# (label-bearing sentence, complains about staff service)
CORE = [
    ("Our waiter ignored us for 20 minutes and never refilled our water.", True),
    ("The pasta was perfectly cooked and the sauce was rich.", False),
    ("Staff were rude when we asked to change tables.", True),
    ("The soup was cold and bland, but the server was lovely.", False),
    ("We waited an hour for our food and nobody apologized.", True),
    ("Great cocktails, cozy atmosphere, will come back.", False),
    ("The host was dismissive and seated us next to the kitchen door.", True),
    ("Portions were tiny for the price.", False),
    ("Our order was wrong twice and the manager shrugged it off.", True),
    ("Fresh ingredients and a creative menu.", False),
    ("The steak was overcooked and tough.", False),
    ("The bartender was friendly and quick.", False),
    ("No one came to take our order until we flagged someone down.", True),
    ("Desserts were the highlight of the night.", False),
    ("The waitress rolled her eyes at our questions about allergens.", True),
    ("Music was a bit loud but the food made up for it.", False),
    ("The fries were soggy and oversalted.", False),
    ("Service was attentive and the chef came out to greet us.", False),
    ("We were rushed out the door before finishing dessert.", True),
    ("The curry had great depth of flavor.", False),
    ("Bread arrived stale.", False),
    ("Our server disappeared after bringing the menus.", True),
    ("Lovely patio with a view of the river.", False),
    ("The fish tasted off and I felt sick afterwards.", False),
    ("Staff argued with each other loudly in front of guests.", True),
    ("Reasonable prices and generous portions.", False),
    ("The wine list is excellent.", False),
    ("The check took 40 minutes to arrive after we asked twice.", True),
    ("Pizza crust was burnt on the bottom.", False),
    ("Kids menu had good options.", False),
    ("The waiter was condescending about our wine choice.", True),
    ("Clean restrooms and a pleasant dining room.", False),
    ("The server forgot our drinks order and then blamed us for it.", True),
    ("The lamb was undercooked and the potatoes were cold.", False),
    ("We had to walk to the bar ourselves because no one checked on our table.", True),
    ("Our server was warm and made great recommendations.", False),
    ("The manager was argumentative when we pointed out a billing error.", True),
    ("The menu is small but everything on it is well made.", False),
    ("Our waiter kept checking his phone instead of helping customers.", True),
    ("The parking lot is tiny and hard to get into.", False),
    ("It took three requests before anyone brought us cutlery.", True),
    ("Too much salt in every dish we tried.", False),
    ("The staff ignored our reservation and made us wait at the door.", True),
    ("The dining room was freezing because of the air conditioning.", False),
    ("Our server was curt and impatient while we ordered.", True),
    ("Excellent coffee and a lovely brunch selection.", False),
    ("They cleared our plates while we were still eating.", True),
    ("The waitstaff went out of their way to celebrate our anniversary.", False),
    ("The burger was dry and the bun was stale.", False),
    ("Nobody greeted us for ten minutes after we sat down.", True),
    ("Prices went up a lot since last year.", False),
    ("The waiter brought the wrong dish and refused to replace it.", True),
    ("Vegetarian options were limited.", False),
    ("The chef accommodated my gluten allergy without fuss.", False),
    ("Staff talked over us and seemed annoyed by every question.", True),
    ("The noodles were bland and overcooked.", False),
    ("Beautiful decor and comfortable seating.", False),
    ("The sushi tasted fresh and was nicely presented.", False),
    ("The tables are packed too close together.", False),
    ("Our waiter explained every dish patiently.", False),
    ("The dessert was far too sweet.", False),
    ("Street noise made it hard to hear each other.", False),
    ("Friendly staff and fast service even on a busy night.", False),
    ("The host lost our booking and then told us it was our fault.", True),
]

# Neutral sentences used to lengthen rows without changing their label.
FILLER = [
    "The restaurant is on the corner of Main Street and 5th Avenue.",
    "We came on a Tuesday evening with two friends from work.",
    "The menu changes with the seasons and lists local farms.",
    "There is a small patio facing the park.",
    "We ordered a bottle of house red to share.",
    "Street parking is available after six o'clock.",
    "The walls are decorated with black-and-white photographs of the city.",
    "They have a separate lunch menu on weekdays.",
    "We started with the bread basket and olives.",
    "The restaurant opened about five years ago.",
    "My partner had the grilled salmon and I had the risotto.",
    "The kitchen is partly open to the dining room.",
    "They take reservations by phone and online.",
    "It was about half full when we arrived.",
    "The dessert menu includes a few seasonal tarts.",
    "We sat at a table near the front window.",
    "There is a private room upstairs for larger groups.",
    "The lighting is dim and there are candles on each table.",
    "They play jazz at a moderate volume.",
    "We were celebrating a friend's birthday.",
    "The cocktail list focuses on classic drinks.",
    "A children's menu is available on request.",
    "The restaurant is a ten-minute walk from the train station.",
    "Most main courses cost between twenty and thirty dollars.",
    "The side dishes are meant for sharing.",
    "There were several families with young kids that night.",
    "We finished the evening with espresso.",
    "The building used to be a bookstore.",
    "They offer a tasting menu on Friday and Saturday nights.",
    "The bread is baked in-house every morning.",
    "Our table had a view of the pizza oven.",
    "The restrooms are downstairs.",
    "The wine list is organized by region.",
    "They also run a small bakery counter by the entrance.",
    "We paid by card and split the bill three ways.",
    "The menu has English and Spanish descriptions.",
    "It had rained earlier, so the patio was closed.",
    "The restaurant is closed on Mondays.",
    "There is a coat rack by the door.",
    "We had the corner booth.",
]

ROW_LENGTHS = {"short": 0, "medium": 5, "long": 18}  # filler sentences per row

COND = ("CONDITION: The review complains about poor service from the restaurant staff "
        "(waiters, hosts, bartenders, managers). Complaints about the food, prices, noise, "
        "temperature or the building do not count.")

GUIDE = """GUIDELINES:
- Count only complaints about how staff behaved or served: being ignored, slow or forgotten orders, rudeness, mistakes they refused to fix, rushing guests, billing disputes handled badly.
- Praise of staff is not a complaint.
- A complaint about the food, even a serious one, does not count unless staff behavior is also criticized.
- Complaints about parking, noise, temperature, prices, decor or seating do not count.
- Neutral descriptions of the restaurant do not count.
- If a review both praises and criticizes the staff, answer true.

EXAMPLES:
Review: "The waiter took our order and then vanished for half an hour." -> true
Review: "The ravioli was gummy and underseasoned." -> false
Review: "Our server laughed at my pronunciation of the dishes." -> true
Review: "Parking was a nightmare on a Saturday." -> false
Review: "The hostess was welcoming and found us a table quickly." -> false
Review: "They charged us for a bottle we never ordered and argued when we complained." -> true
Review: "The room was too dark to read the menu." -> false
Review: "The soup was cold, and when we mentioned it the waiter just walked away." -> true
Review: "A little pricey, but worth it for the view." -> false
Review: "Nobody offered us water the entire evening." -> true
Review: "The chef's special was bland." -> false
Review: "The bartender poured our drinks slowly and ignored us while chatting with friends." -> true
Review: "Staff were attentive without hovering." -> false
Review: "We were told to hurry because another group had booked our table." -> true
Review: "The cake was dry." -> false
Review: "The manager apologized sincerely for the delay and comped our dessert." -> false"""

INSTRUCTIONS = {"short": COND, "long": COND + "\n\n" + GUIDE}


def make_rows(length, seed=7):
    rng = random.Random(seed)
    rows = []
    for sentence, label in CORE:
        extra = rng.sample(FILLER, ROW_LENGTHS[length])
        extra.insert(rng.randint(0, len(extra)), sentence)
        rows.append((" ".join(extra), label))
    return rows


def post(path, body=None, timeout=600):
    r = requests.post(BASE + path, json=body, timeout=timeout)
    r.raise_for_status()
    return r.json() if r.content else None


def keys_schema(n):
    keys = [str(i) for i in range(1, n + 1)]
    return {"type": "object", "properties": {k: {"type": "boolean"} for k in keys},
            "required": keys, "additionalProperties": False}


def row_request(row, instr, instr_first):
    ask = "Answer true if the review satisfies the condition, false otherwise."
    user = (f"{instr}\n\nREVIEW:\n{row}\n\n{ask}" if instr_first
            else f"REVIEW:\n{row}\n\n{instr}\n{ask}")
    return {"model": MODEL, "temperature": 0, "max_tokens": 3,
            "structured_outputs": {"choice": ["true", "false"]},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}


def block_request(rows, instr):
    listing = "\n".join(f"[{i}] {text}" for i, text in enumerate(rows, 1))
    user = (f"{instr}\n\nREVIEWS:\n{listing}\n\nFor each review, answer true if it satisfies "
            "the condition, false otherwise. Return an object with one key per review number.")
    return {"model": MODEL, "temperature": 0, "max_tokens": 8 * len(rows) + 16,
            "structured_outputs": {"json": keys_schema(len(rows))},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}


def build(method, rows, instr):
    """Returns [(request body, [row indices it answers])]."""
    texts = [t for t, _ in rows]
    if method.startswith("row-"):
        first = method == "row-instr-first"
        return [(row_request(t, instr, first), [i]) for i, t in enumerate(texts)]
    b = int(method.split("-")[1])
    return [(block_request(texts[s:s + b], instr), list(range(s, min(s + b, len(texts)))))
            for s in range(0, len(texts), b)]


def parse(body, idx, text):
    if "json" not in body["structured_outputs"]:
        return {idx[0]: text.strip() == "true"}
    try:
        obj = json.loads(text)
        return {i: obj.get(str(k)) is True for k, i in enumerate(idx, 1) if str(k) in obj}
    except json.JSONDecodeError:
        return {}


class KVSampler(threading.Thread):
    """Polls Kalypso's scheduler_state for peak KV-cache usage during a run."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0.0
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                s = requests.get(BASE + "/v1/semantic/scheduler_state", timeout=2).json()
                self.peak = max(self.peak, s["kv_cache_usage"])
            except requests.RequestException:
                pass
            self.stop.wait(0.1)


def run_once(method, rows, instr):
    reqs = build(method, rows, instr)
    post("/reset_prefix_cache")
    sampler = KVSampler()
    sampler.start()
    start = time.perf_counter()
    with ThreadPoolExecutor(len(reqs)) as ex:
        resps = list(ex.map(lambda r: post("/v1/chat/completions", r[0]), reqs))
    wall = time.perf_counter() - start
    sampler.stop.set()
    sampler.join()

    answers, prompt, cached, output, invalid = {}, 0, 0, 0, 0
    for (body, idx), resp in zip(reqs, resps):
        got = parse(body, idx, resp["choices"][0]["message"]["content"])
        invalid += len(idx) - len(got)
        answers.update(got)
        u = resp["usage"]
        prompt += u["prompt_tokens"]
        cached += (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        output += u["completion_tokens"]
    correct = sum(answers.get(i) == label for i, (_, label) in enumerate(rows))
    return dict(wall_s=round(wall, 3), requests=len(reqs), prompt_tokens=prompt,
                cached_tokens=cached, output_tokens=output, correct=correct,
                invalid=invalid, peak_kv=round(sampler.peak, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results.csv"))
    ap.add_argument("--lengths", default="short,medium,long")
    ap.add_argument("--instructions", default="short,long")
    ap.add_argument("--methods", default="row-data-first,row-instr-first,block-4,block-8,block-16,block-32")
    args = ap.parse_args()
    methods = args.methods.split(",")

    # Warm-up: compile each block schema and load kernels outside the timed runs.
    for m in methods:
        if m.startswith("block-"):
            b = int(m.split("-")[1])
            post("/v1/chat/completions", {**block_request(["x"] * b, COND), "max_tokens": 1})
    post("/v1/chat/completions", {**row_request("x", COND, True), "max_tokens": 1})

    new = not args.out.exists()
    with args.out.open("a", newline="") as f:
        w = None
        for length in args.lengths.split(","):
            rows = make_rows(length)
            for ins in args.instructions.split(","):
                for m in methods:
                    for rep in range(args.reps):
                        res = dict(row_length=length, instruction=ins, method=m, rep=rep,
                                   **run_once(m, rows, INSTRUCTIONS[ins]))
                        if w is None:
                            w = csv.DictWriter(f, fieldnames=res.keys())
                            if new:
                                w.writeheader()
                        w.writerow(res)
                        f.flush()
                        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
