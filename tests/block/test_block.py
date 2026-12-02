"""Unit tests for block operators (CPU only, fake model).

Run:  .venv/bin/python -m pytest tests/block -q
"""

import asyncio
import json
import time

import pytest

from fake_model import Faults, join_match, make_client, mapped, truth  # noqa: F401  (sets sys.path)
from block.config import BlockConfig, OpSpec
from block.core import Row
from block.engine import BlockPipeline
from block.former import BlockFormer
from block.ordering import assign_survival, order_block, survival_probabilities
from block.sizing import TrummerInputs, filter_block_size, trummer_optimum
from block.validate import parse_join_1xj, parse_join_kxj, parse_rows


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ validator

def test_parse_rows_guided_ok():
    p = parse_rows('{"1": true, "2": false}', ["1", "2"], "filter", "guided")
    assert p.ok and p.answers == {"1": True, "2": False}


def test_parse_rows_missing_invented_duplicate():
    p = parse_rows('{"1": true, "1": false, "3": true}', ["1", "2"], "filter", "guided")
    assert p.problems == {"invented": 1, "duplicate": 1, "missing": 1}
    assert p.answers == {}          # conflicting duplicate is not trusted


def test_parse_rows_text_truncated():
    p = parse_rows("1: TRUE\n2: FALSE", ["1", "2", "3"], "filter", "text", "length")
    assert p.problems["truncated"] == 1 and p.problems["missing"] == 1
    assert p.answers == {"1": True, "2": False}


def test_parse_rows_malformed():
    p = parse_rows("no idea", ["1"], "filter", "text")
    assert "malformed" in p.problems and not p.answers


def test_parse_map_text():
    p = parse_rows("1: alpha beta\n2: gamma\nEND", ["1", "2"], "map", "text")
    assert p.ok and p.answers == {"1": "alpha beta", "2": "gamma"}


def test_parse_join():
    p = parse_join_1xj('{"matches": [3, 1, 3, 9], "done": true}', 5, "guided")
    assert p.answers["matches"] == [1, 3] and p.problems == {"duplicate": 1, "invented": 1}
    assert p.complete
    p = parse_join_1xj('{"matches": [1', 5, "guided", "length")
    assert not p.complete
    p = parse_join_1xj("MATCHES: NONE\nEND", 5, "text")
    assert p.complete and p.answers["matches"] == []
    p = parse_join_kxj("PAIRS: L1-R2, L2-R1\nEND", 2, 2, "text")
    assert p.complete and p.answers["pairs"] == [(1, 2), (2, 1)]


# ------------------------------------------------------------------ sizing

def test_filter_block_size_eq4():
    assert filter_block_size(t=16384, p=384, s=500, s_verdict=8) == (16384 - 384) // 508


def test_trummer_prefers_larger_blocks_when_cheap():
    x = TrummerInputs(n1=10, n2=17, s1=2100, s2=40, p=150, sigma=0.3, t=16384)
    opt = trummer_optimum(x)
    assert opt["fits"] and opt["b2"] == 17   # the whole right side fits


# ------------------------------------------------------------------ ordering

def test_survival_ordering():
    rows = [Row(rid=str(i), text=t, tokens=n) for i, (t, n) in enumerate(
        [("cat dog", 10), ("medical error drug dose", 100), ("drug", 50), ("nothing here", 200)])]
    assign_survival(rows, "medical drug error")
    ordered = order_block(rows, "survival")
    assert ordered[0].rid == "1"                 # long and likely to survive
    assert ordered[-1].rid in ("0", "3")
    probs = survival_probabilities([r.text for r in rows], "medical drug error")
    assert max(probs) <= 1 and min(probs) > 0


# ------------------------------------------------------------------ former

def test_former_size_linger_eof():
    async def go():
        got = []

        async def emit(rows, reason):
            got.append((len(rows), reason))
        f = BlockFormer(size=3, linger_ms=30, emit=emit)
        for i in range(4):
            await f.add(Row(rid=str(i), text="x", tokens=1))
        assert got == [(3, "size")]
        await asyncio.sleep(0.06)
        assert got == [(3, "size"), (1, "linger")]
        await f.add(Row(rid="9", text="x", tokens=1))
        await f.close()
        assert got[-1] == (1, "eof")
    run(go())


def test_former_token_cap():
    async def go():
        got = []

        async def emit(rows, reason):
            got.append((len(rows), reason))
        f = BlockFormer(size=10, linger_ms=None, emit=emit, max_tokens=25)
        for i in range(4):
            await f.add(Row(rid=str(i), text="x", tokens=10))
        await f.close()
        assert got == [(2, "tokens"), (2, "eof")]
    run(go())


# ------------------------------------------------------------------ engine

def medec_rows(n=12):
    return [Row(rid=f"n{i}", text=(f"keep note {i}" if i % 3 else f"drop note {i}")) for i in range(n)]


def fmm(policy, block=4, mode="pipelined", output_mode="guided", faults=None, theta=0.5, ordering="none"):
    client, faults = make_client(output_mode, faults)
    cfg = BlockConfig(mode=mode, policy=policy, theta=theta, linger_ms=20,
                      output_mode=output_mode, ordering=ordering)
    specs = [OpSpec("filter", "keep?", block_size=block, label="f"),
             OpSpec("map", "first word", block_size=block, label="m1"),
             OpSpec("map", "first word again", block_size=block, label="m2")]
    pipe = BlockPipeline(specs, cfg, client)
    out = run(pipe.run(medec_rows()))
    return pipe, out, client


@pytest.mark.parametrize("policy", ["fixed", "always", "threshold"])
@pytest.mark.parametrize("output_mode", ["guided", "text"])
@pytest.mark.parametrize("mode", ["pipelined", "materialized"])
def test_filter_map_map_complete(policy, output_mode, mode):
    pipe, out, client = fmm(policy, output_mode=output_mode, mode=mode)
    ids = sorted(r.rid for r in out)
    expect = sorted(f"n{i}" for i in range(12) if i % 3)
    assert ids == expect
    for r in out:
        assert r.outputs["f"] is True and r.outputs["m1"] == "KEEP" and r.outputs["m2"] == "KEEP"
    # filter answered every input row
    assert len(pipe.answers["f"]) == 12


def test_fixed_continues_conversation():
    pipe, out, client = fmm("fixed")
    # 3 filter blocks + 3 kept map blocks x 2 maps = 9 calls, no recovery
    assert len(client.calls) == 9
    cont = [c for c in client.calls if c["messages"][-2]["role"] == "assistant"]
    assert len(cont) == 6        # every map call continues its block's conversation
    s = pipe.trace.summary()
    assert s["recovery_calls"] == 0


def test_always_reform_packs_dense_blocks():
    pipe, out, client = fmm("always")
    sizes = [e["size"] for e in pipe.trace.events if e["kind"] == "block_done" and e["stage"] == 1]
    assert sorted(sizes) == [4, 4]          # 8 survivors re-packed into 2 full blocks


def test_threshold_policy():
    # survivors per block of 4: 2 or 3 -> occupancy 0.5/0.75
    pipe, _, _ = fmm("threshold", theta=0.7)
    c = pipe.trace.counters
    assert c.get("decision.0.keep", 0) + c.get("decision.0.reform", 0) == 3
    assert c.get("decision.0.reform", 0) >= 1


@pytest.mark.parametrize("fault", ["drop_first", "invent", "truncate", "garbage", "duplicate_conflict"])
def test_recovery_complete(fault):
    f = Faults()
    setattr(f, fault, 2)
    pipe, out, client = fmm("always", faults=f)
    assert sorted(r.rid for r in out) == sorted(f"n{i}" for i in range(12) if i % 3)
    s = pipe.trace.summary()
    if fault != "invent":           # an invented id alone leaves all real rows answered
        assert s["recovery_calls"] >= 1
    assert sum(c.problems.get("invented", 0) for c in pipe.trace.calls) == (2 if fault == "invent" else 0)


def contracts():
    left = [Row(rid=f"c{i}", text=t) for i, t in enumerate(
        ["keep apple banana", "drop apple", "keep cherry", "keep grape melon"])]
    right = [Row(rid=f"h{i}", text=t) for i, t in enumerate(
        ["apple keep", "banana", "cherry keep", "melon keep", "kiwi"])]
    return left, right


def expected_fjf(left, right):
    out = set()
    for l in left:
        if not truth(l.text):
            continue
        for r in right:
            if join_match(l.text, r.text) and truth(r.text):
                out.add(f"{l.rid}|{r.rid}")
    return out


@pytest.mark.parametrize("shape,j,k", [("1xj", 2, 1), ("1xj", 5, 1), ("kxj", 3, 2)])
@pytest.mark.parametrize("policy", ["fixed", "always", "threshold"])
def test_filter_join_filter(shape, j, k, policy):
    left, right = contracts()
    client, _ = make_client("guided")
    cfg = BlockConfig(policy=policy, linger_ms=10)
    specs = [OpSpec("filter", "keep?", block_size=2, label="f1"),
             OpSpec("join", "share a word", block_size=j, right=right, join_shape=shape, k=k, label="j"),
             OpSpec("filter", "keep?", block_size=3, label="f2")]
    pipe = BlockPipeline(specs, cfg, client)
    out = run(pipe.run(left))
    assert {r.rid for r in out} == expected_fjf(left, right)


def test_join_truncation_recovered():
    left, right = contracts()
    f = Faults()
    f.truncate = 1
    client, _ = make_client("guided", f)
    specs = [OpSpec("join", "share a word", block_size=5, right=right, label="j")]
    pipe = BlockPipeline(specs, BlockConfig(), client)
    out = run(pipe.run(left))
    exp = {f"{l.rid}|{r.rid}" for l in left for r in right if join_match(l.text, r.text)}
    assert {r.rid for r in out} == exp
    assert pipe.trace.counters.get("j.blocks_recovered") == 1


def test_pipeline_overlap():
    """Downstream stages start before upstream stages finish."""
    left, right = contracts()
    left = left * 1
    client, _ = make_client("guided", delay=0.02)
    cfg = BlockConfig(policy="always", linger_ms=5, max_inflight=1)
    specs = [OpSpec("filter", "keep?", block_size=1, label="f1"),
             OpSpec("join", "share a word", block_size=1, right=right, label="j"),
             OpSpec("filter", "keep?", block_size=1, label="f2")]
    pipe = BlockPipeline(specs, cfg, client)
    run(pipe.run(left))
    t = pipe.trace
    first_start = {s: min(c.start for c in t.calls if c.stage == s) for s in range(3)}
    last_end = {s: max(c.end for c in t.calls if c.stage == s) for s in range(3)}
    assert first_start[1] < last_end[0]
    assert first_start[2] < last_end[1]


def test_materialized_no_overlap():
    left, right = contracts()
    client, _ = make_client("guided", delay=0.01)
    cfg = BlockConfig(mode="materialized", policy="always", linger_ms=5)
    specs = [OpSpec("filter", "keep?", block_size=1, label="f1"),
             OpSpec("join", "share a word", block_size=1, right=right, label="j"),
             OpSpec("filter", "keep?", block_size=1, label="f2")]
    pipe = BlockPipeline(specs, cfg, client)
    run(pipe.run(left))
    t = pipe.trace
    first_start = {s: min(c.start for c in t.calls if c.stage == s) for s in range(3)}
    last_end = {s: max(c.end for c in t.calls if c.stage == s) for s in range(3)}
    assert first_start[1] >= last_end[0] and first_start[2] >= last_end[1]


def test_top_k_fanout():
    left, right = contracts()
    client, _ = make_client("guided")
    specs = [OpSpec("join", "share a word", block_size=5, right=right, top_k=2, label="j")]
    pipe = BlockPipeline(specs, BlockConfig(), client)
    run(pipe.run(left))
    assert all(len([p for p in pipe.evaluated_pairs["j"] if p[0] == l.rid]) == 2 for l in left)


def test_ordering_in_pipeline_keeps_answers():
    pipe, out, _ = fmm("always", ordering="survival")
    assert sorted(r.rid for r in out) == sorted(f"n{i}" for i in range(12) if i % 3)
