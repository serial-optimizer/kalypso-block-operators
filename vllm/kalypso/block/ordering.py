"""Survival-aware tuple ordering (BM25).

Before rows are packed into blocks for a filter, a BM25 score of each row
against the filter's predicate estimates P_i, the probability the row survives
the filter (no labels are used).  Rows are then ordered so that rows likely to
survive come first: when a block is later re-formed from the survivors, the
leading rows - and so the longest possible prompt prefix - are unchanged, and
the next operator's call hits the prefix cache for them.

Two orderings are provided:
  * ``survival``          descending L_i * P_i / (1 - P_i): maximises the
                          expected reused prefix if survivals are independent
  * ``survival_proposal`` descending L_i / P_i  (the formula in the proposal)
The report compares both.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("""a an the of to in on for and or is are was were be been being this that these
those it its with as by at from if any all only not no do does did should would can could may
might will shall must than then there their they them we you your our his her he she which who
whom whose what when where why how into out about over under such each other some more most own
same so too very just also answer true false return row rows""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / self.n) if self.n else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def score(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            dl = len(d) or 1
            for t in q:
                f = tf.get(t, 0)
                if not f:
                    continue
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out.append(s)
        return out


def survival_probabilities(texts: list[str], predicate: str, floor: float = 0.05) -> list[float]:
    """Map BM25 scores to (floor, 1] by rank-normalising them."""
    if not texts:
        return []
    scores = BM25(texts).score(predicate)
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    n = len(scores)
    p = [0.0] * n
    for rank, i in enumerate(order):
        p[i] = floor + (1 - floor) * ((rank + 1) / n)
    return p


def assign_survival(rows, predicate: str) -> None:
    """Set ``row.p_survive`` for every row (BM25 over the whole input, so IDF
    statistics come from the full relation, not one block)."""
    probs = survival_probabilities([r.text for r in rows], predicate)
    for r, p in zip(rows, probs):
        r.p_survive = p


def order_block(rows, how: str, seed: int = 0):
    """Order the rows of one block before it is sent (``p_survive`` must be set)."""
    rows = list(rows)
    if how == "none" or len(rows) < 2:
        return rows
    if how == "random":
        random.Random(seed).shuffle(rows)
        return rows
    length = [max(1, r.tokens or len(r.text) // 4) for r in rows]
    p = [min(0.99, max(1e-6, r.p_survive)) for r in rows]
    if how == "survival":
        # Expected reused prefix = sum_i L_i * prod_{j<=i} P_j.  An exchange
        # argument on adjacent rows shows it is maximised by sorting on
        # L_i * P_i / (1 - P_i), descending.
        key = [length[i] * p[i] / (1 - p[i]) for i in range(len(rows))]
    elif how == "survival_proposal":
        key = [length[i] / p[i] for i in range(len(rows))]
    else:
        raise ValueError(how)
    idx = sorted(range(len(rows)), key=lambda i: -key[i])
    return [rows[i] for i in idx]
