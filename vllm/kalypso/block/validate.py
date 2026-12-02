"""Parse and validate block replies.

Every reply is checked for: malformed output, missing row ids, duplicate row
ids (with conflicting answers), invented row ids, and truncation (the engine
stopped on length, or the completion marker is absent).  The parser returns the
answers it could trust plus a count of each problem; rows without a trusted
answer are recovered by the operator (re-asked in a smaller block, then alone).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

PROBLEMS = ("malformed", "missing", "duplicate", "invented", "truncated")

_TRUE = {"true", "yes", "1", "t", "y"}
_FALSE = {"false", "no", "0", "f", "n"}


@dataclass
class Parsed:
    answers: dict[str, Any] = field(default_factory=dict)
    problems: dict[str, int] = field(default_factory=dict)
    complete: bool = True   # join: the completion marker was seen

    def add(self, kind: str, n: int = 1):
        if n:
            self.problems[kind] = self.problems.get(kind, 0) + n

    @property
    def ok(self) -> bool:
        return not self.problems


def _strip_fences(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^<think>.*?</think>\s*", "", text, flags=re.S)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        return m.group(1).strip()
    return text


def _load_json_object(text: str):
    """Return (obj, duplicate_keys) or (None, []) if not a JSON object."""
    dups: list[str] = []

    def hook(pairs):
        seen = {}
        for k, v in pairs:
            if k in seen:
                dups.append(k)
                if seen[k] != v:
                    seen[k] = _CONFLICT
                continue
            seen[k] = v
        return seen

    text = _strip_fences(text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None, []
    try:
        obj = json.loads(text[start:end + 1], object_pairs_hook=hook)
    except json.JSONDecodeError:
        return None, []
    if not isinstance(obj, dict):
        return None, []
    return obj, dups


class _Conflict:
    def __repr__(self):
        return "<conflict>"


_CONFLICT = _Conflict()


def _as_bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().strip(".").lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    return None


def _norm_label(lab: str) -> str:
    return str(lab).strip().strip("[]()#").strip()


# ------------------------------------------------------------- filter / map

def parse_rows(text: str, expected: list[str], kind: str, output_mode: str,
               finish_reason: str = "stop") -> Parsed:
    """Parse a filter (bool per row) or map (string per row) reply."""
    out = Parsed()
    expected_set = set(expected)
    raw: dict[str, Any] = {}
    dup_labels: set[str] = set()

    obj, dups = (None, [])
    if output_mode == "guided" or (text or "").lstrip().startswith(("{", "```")):
        obj, dups = _load_json_object(text)

    if obj is not None:
        for k, v in obj.items():
            raw[_norm_label(k)] = v
        dup_labels.update(_norm_label(d) for d in dups)
        saw_end = True
    else:
        saw_end = False
        line_re = re.compile(r"^\s*(?:row\s*)?\[?([A-Za-z]?\d+)\]?\s*[:\-=]\s*(.*?)\s*$", re.I)
        for line in _strip_fences(text).splitlines():
            if line.strip().upper() in ("END", "END."):
                saw_end = True
                continue
            m = line_re.match(line)
            if not m:
                continue
            lab, val = _norm_label(m.group(1)), m.group(2)
            if lab in raw:
                dup_labels.add(lab)
                if raw[lab] != val:
                    raw[lab] = _CONFLICT
                continue
            raw[lab] = val
        if not raw:
            out.add("malformed")

    if finish_reason == "length" or (output_mode == "text" and not saw_end and raw):
        out.add("truncated")
        out.complete = False

    invented = [lab for lab in raw if lab not in expected_set]
    out.add("invented", len(invented))
    out.add("duplicate", len(dup_labels & expected_set))

    for lab in expected:
        if lab not in raw:
            continue
        v = raw[lab]
        if v is _CONFLICT:
            continue
        if kind == "filter":
            b = _as_bool(v)
            if b is None:
                out.add("malformed")
                continue
            out.answers[lab] = b
        else:
            s = v if isinstance(v, str) else json.dumps(v)
            s = s.strip()
            if not s:
                out.add("malformed")
                continue
            out.answers[lab] = s
    missing = [lab for lab in expected if lab not in raw]
    out.add("missing", len(missing))
    return out


# ---------------------------------------------------------------------- join

def parse_join_1xj(text: str, j: int, output_mode: str,
                   finish_reason: str = "stop") -> Parsed:
    """answers = {"matches": sorted list of candidate numbers}; complete only if
    the completion marker was seen and no truncation."""
    out = Parsed()
    matches: list[int] = []
    marker = False
    obj, _ = (None, [])
    if output_mode == "guided" or (text or "").lstrip().startswith(("{", "```")):
        obj, _ = _load_json_object(text)
    if obj is not None:
        marker = obj.get("done") is True
        vals = obj.get("matches")
        if not isinstance(vals, list):
            out.add("malformed")
            vals = []
        for v in vals:
            try:
                matches.append(int(str(v).strip().strip("[]")))
            except ValueError:
                out.add("malformed")
    else:
        body = _strip_fences(text)
        m = re.search(r"MATCHES\s*:\s*(.*)", body, re.I)
        marker = bool(re.search(r"^\s*END\.?\s*$", body, re.I | re.M))
        if not m:
            out.add("malformed")
        else:
            payload = m.group(1).strip()
            if payload.upper().startswith("NONE"):
                pass
            else:
                for tok in re.split(r"[,\s]+", payload):
                    tok = tok.strip().strip("[]")
                    if not tok:
                        continue
                    try:
                        matches.append(int(tok))
                    except ValueError:
                        out.add("malformed")
    if finish_reason == "length" or not marker:
        out.add("truncated")
        out.complete = False
    seen = set()
    clean = []
    for v in matches:
        if v < 1 or v > j:
            out.add("invented")
            continue
        if v in seen:
            out.add("duplicate")
            continue
        seen.add(v)
        clean.append(v)
    out.answers["matches"] = sorted(clean)
    return out


def parse_join_kxj(text: str, k: int, j: int, output_mode: str,
                   finish_reason: str = "stop") -> Parsed:
    out = Parsed()
    pairs: list[tuple[int, int]] = []
    marker = False
    raw_pairs: list = []
    obj, _ = (None, [])
    if output_mode == "guided" or (text or "").lstrip().startswith(("{", "```")):
        obj, _ = _load_json_object(text)
    if obj is not None:
        marker = obj.get("done") is True
        raw_pairs = obj.get("pairs") if isinstance(obj.get("pairs"), list) else None
        if raw_pairs is None:
            out.add("malformed")
            raw_pairs = []
        raw_pairs = [tuple(p) if isinstance(p, (list, tuple)) else p for p in raw_pairs]
    else:
        body = _strip_fences(text)
        m = re.search(r"PAIRS\s*:\s*(.*)", body, re.I)
        marker = bool(re.search(r"^\s*END\.?\s*$", body, re.I | re.M))
        if not m:
            out.add("malformed")
        elif not m.group(1).strip().upper().startswith("NONE"):
            raw_pairs = re.findall(r"(L\d+)\s*[-x,/]\s*(R\d+)", m.group(1), re.I)
    for p in raw_pairs:
        try:
            a, b = p
            li = int(str(a).strip().upper().lstrip("L"))
            ri = int(str(b).strip().upper().lstrip("R"))
        except (ValueError, TypeError):
            out.add("malformed")
            continue
        if not (1 <= li <= k and 1 <= ri <= j):
            out.add("invented")
            continue
        if (li, ri) in pairs:
            out.add("duplicate")
            continue
        pairs.append((li, ri))
    if finish_reason == "length" or not marker:
        out.add("truncated")
        out.complete = False
    out.answers["pairs"] = sorted(pairs)
    return out


def parse_single_bool(text: str) -> bool | None:
    """Per-tuple fallback answer (TRUE/FALSE)."""
    t = _strip_fences(text).strip().lower()
    obj, _ = _load_json_object(text)
    if obj is not None:
        for v in obj.values():
            b = _as_bool(v)
            if b is not None:
                return b
    m = re.search(r"\b(true|false|yes|no)\b", t)
    if not m:
        return None
    return m.group(1) in ("true", "yes")
