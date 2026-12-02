"""Analytical block sizes.

Filter (the proposal's modified Trummer rule for one relation, eq. 1-4):
    T(B) = p + B (s + s_verdict) <= t   =>   B* = floor((t - p) / (s + s_verdict))

Join (Trummer, "Implementing Semantic Join Operators Efficiently", 2025): a
block nested-loop join puts b1 tuples of R1 and b2 tuples of R2 in one prompt.
For |R1| = n1, |R2| = n2, instruction tokens p, average tuple sizes s1, s2,
selectivity sigma and output tokens per match s_o, one prompt costs
    p + b1 s1 + b2 s2           input tokens
    b1 b2 sigma s_o (+ s_end)   output tokens
and there are ceil(n1/b1) ceil(n2/b2) prompts.  The model chooses (b1, b2)
minimising total token cost  c_in * input + c_out * output  subject to the
context constraint  p + b1 s1 + b2 s2 + b1 b2 sigma s_o <= t.
The minimisation is done exactly over the integer grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def filter_block_size(t: int, p: float, s: float, s_verdict: float, cap: int | None = None) -> int:
    b = int(math.floor((t - p) / (s + s_verdict))) if s + s_verdict > 0 else 1
    b = max(1, b)
    return min(b, cap) if cap else b


@dataclass
class TrummerInputs:
    n1: int
    n2: int
    s1: float
    s2: float
    p: float
    sigma: float
    s_o: float = 6.0
    s_end: float = 6.0
    t: int = 16384
    c_in: float = 1.0
    c_out: float = 4.0   # output tokens cost more (decode); ratio is configurable


def trummer_cost(x: TrummerInputs, b1: int, b2: int) -> float:
    calls = math.ceil(x.n1 / b1) * math.ceil(x.n2 / b2)
    inp = x.p + b1 * x.s1 + b2 * x.s2
    out = b1 * b2 * x.sigma * x.s_o + x.s_end
    return calls * (x.c_in * inp + x.c_out * out)


def trummer_fits(x: TrummerInputs, b1: int, b2: int) -> bool:
    return x.p + b1 * x.s1 + b2 * x.s2 + b1 * b2 * x.sigma * x.s_o + x.s_end <= x.t


def trummer_optimum(x: TrummerInputs, max_b1: int | None = None, max_b2: int | None = None):
    best = None
    for b1 in range(1, (max_b1 or x.n1) + 1):
        if not trummer_fits(x, b1, 1):
            break
        for b2 in range(1, (max_b2 or x.n2) + 1):
            if not trummer_fits(x, b1, b2):
                break
            c = trummer_cost(x, b1, b2)
            if best is None or c < best[0]:
                best = (c, b1, b2)
    if best is None:
        return {"b1": 1, "b2": 1, "cost": trummer_cost(x, 1, 1), "fits": False}
    return {"b1": best[1], "b2": best[2], "cost": best[0], "fits": True}


def trummer_optimum_fixed_b1(x: TrummerInputs, b1: int = 1):
    """Best b2 when the left block size is fixed (our 1 x j join)."""
    best = None
    for b2 in range(1, x.n2 + 1):
        if not trummer_fits(x, b1, b2):
            break
        c = trummer_cost(x, b1, b2)
        if best is None or c < best[0]:
            best = (c, b2)
    return {"b1": b1, "b2": best[1] if best else 1, "cost": best[0] if best else None}
