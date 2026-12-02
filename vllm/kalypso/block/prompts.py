"""Block prompts and output schemas.

Layout is row-first: [system][rows][task].  Rows come before the instruction so
that (a) a block kept across operators can continue its conversation and reuse
the whole previous prompt from the prefix cache, and (b) a re-formed block
whose leading rows survived shares a prefix with the call that filtered them.

Every row is shown with a local label "1".."k" (its position in the block),
which is mapped back to the row's stable id after parsing.
"""

from __future__ import annotations

import json

SYSTEM = (
    "You are a precise data-processing engine that executes semantic operators "
    "over numbered rows. Treat every row independently: the answer for one row "
    "must depend only on that row (and the shared context, if any). Answer for "
    "exactly the requested row numbers, once each, in the required format."
)


def system_msg():
    return {"role": "system", "content": SYSTEM}


def _row_block_text(labels_texts: list[tuple[str, str]], shared: str | None,
                    header: str = "ROWS") -> str:
    parts = []
    if shared is not None:
        parts.append("SHARED CONTEXT:\n" + shared.strip())
    parts.append(f"{header}:")
    for lab, txt in labels_texts:
        parts.append(f"[{lab}]\n{txt.strip()}")
    return "\n\n".join(parts)


def rows_messages(block, idxs=None) -> list[dict]:
    """User message(s) presenting the rows (all of them, or the given indices).

    Rows sharing one parent (pairs from a join) show the parent once, laid out
    exactly like the join prompt ([LEFT RECORD][CANDIDATES]), so a block
    re-formed from one parent's pairs shares the [system + left record] prefix
    with the join call that produced them.  Mixed parents are shown in groups.
    """
    idxs = list(range(block.size)) if idxs is None else list(idxs)
    rows = [block.rows[i] for i in idxs]
    parents = {r.parent for r in rows}
    if len(parents) == 1 and rows and rows[0].shared is not None:
        items = "\n\n".join(f"[{block.label(i)}]\n{block.rows[i].text.strip()}" for i in idxs)
        return [{"role": "user", "content": "LEFT RECORD:\n" + rows[0].shared.strip()},
                {"role": "user", "content": "CANDIDATES:\n\n" + items}]
    return [rows_message(block, idxs)]


def rows_message(block, idxs=None) -> dict:
    idxs = list(range(block.size)) if idxs is None else list(idxs)
    rows = [block.rows[i] for i in idxs]
    if any(r.shared is not None for r in rows):
        groups: dict = {}
        for i in idxs:
            groups.setdefault(block.rows[i].parent, []).append(i)
        chunks = []
        for gi, (parent, members) in enumerate(groups.items(), 1):
            shared = block.rows[members[0]].shared or ""
            items = "\n\n".join(f"[{block.label(i)}]\n{block.rows[i].text.strip()}"
                                for i in members)
            chunks.append(f"GROUP {gi} SHARED CONTEXT:\n{shared.strip()}\n\nGROUP {gi} ITEMS:\n{items}")
        text = "\n\n".join(chunks)
    else:
        text = _row_block_text([(block.label(i), block.rows[i].text) for i in idxs], None)
    return {"role": "user", "content": text}


# ----------------------------------------------------------------- filter/map

def _labels_str(labels):
    return ", ".join(labels)


def filter_task(instruction: str, labels: list[str], output_mode: str) -> str:
    head = (
        "TASK: semantic filter.\n"
        f"Condition: {instruction.strip()}\n"
        f"Decide for each of these rows: {_labels_str(labels)}.\n"
    )
    if output_mode == "guided":
        return head + (
            "Return a JSON object mapping each row number (as a string) to true "
            "if the row satisfies the condition and false otherwise. "
            'Example: {"1": true, "2": false}.'
        )
    return head + (
        "Return one line per row, in order, formatted exactly as '<row>: TRUE' or "
        "'<row>: FALSE', and then a final line 'END'. No other text."
    )


def map_task(instruction: str, labels: list[str], output_mode: str) -> str:
    head = (
        "TASK: semantic map.\n"
        f"Instruction: {instruction.strip()}\n"
        f"Apply the instruction to each of these rows: {_labels_str(labels)}.\n"
        "Each answer must be short, on a single line, with no explanation.\n"
    )
    if output_mode == "guided":
        return head + (
            "Return a JSON object mapping each row number (as a string) to its "
            'answer string. Example: {"1": "...", "2": "..."}.'
        )
    return head + (
        "Return one line per row, in order, formatted exactly as '<row>: <answer>', "
        "and then a final line 'END'. No other text."
    )


def filter_schema(labels):
    return {
        "type": "object",
        "properties": {lab: {"type": "boolean"} for lab in labels},
        "required": list(labels),
        "additionalProperties": False,
    }


def map_schema(labels, max_chars: int = 400):
    return {
        "type": "object",
        "properties": {lab: {"type": "string", "maxLength": max_chars} for lab in labels},
        "required": list(labels),
        "additionalProperties": False,
    }


# ----------------------------------------------------------------------- join

def join_1xj_messages(left_text: str, cand_texts: list[str], instruction: str,
                      output_mode: str) -> list[dict]:
    labels = [str(i + 1) for i in range(len(cand_texts))]
    cands = "\n\n".join(f"[{lab}]\n{t.strip()}" for lab, t in zip(labels, cand_texts))
    task = (
        "TASK: semantic join.\n"
        f"Condition: {instruction.strip()}\n"
        f"For each candidate {labels[0]}..{labels[-1]}, decide whether the LEFT "
        "record and that candidate together satisfy the condition.\n"
    )
    if output_mode == "guided":
        task += ('Return a JSON object {"matches": [<candidate numbers that satisfy '
                 'the condition>], "done": true}. Use an empty list if none match.')
    else:
        task += ("Return exactly two lines: 'MATCHES: <comma-separated candidate "
                 "numbers, or NONE>' and then 'END'. No other text.")
    return [
        system_msg(),
        {"role": "user", "content": "LEFT RECORD:\n" + left_text.strip()},
        {"role": "user", "content": "CANDIDATES:\n\n" + cands},
        {"role": "user", "content": task},
    ]


def join_kxj_messages(left_texts: list[str], right_texts: list[str], instruction: str,
                      output_mode: str) -> list[dict]:
    llabs = [f"L{i + 1}" for i in range(len(left_texts))]
    rlabs = [f"R{i + 1}" for i in range(len(right_texts))]
    left = "\n\n".join(f"[{lab}]\n{t.strip()}" for lab, t in zip(llabs, left_texts))
    right = "\n\n".join(f"[{lab}]\n{t.strip()}" for lab, t in zip(rlabs, right_texts))
    task = (
        "TASK: semantic join.\n"
        f"Condition: {instruction.strip()}\n"
        "Consider every pair of one LEFT record and one RIGHT record and list the "
        "pairs that together satisfy the condition.\n"
    )
    if output_mode == "guided":
        task += ('Return a JSON object {"pairs": [["L<i>", "R<j>"], ...], "done": true}. '
                 "Use an empty list if no pair matches.")
    else:
        task += ("Return exactly two lines: 'PAIRS: <comma-separated L<i>-R<j> pairs, "
                 "or NONE>' and then 'END'. No other text.")
    return [
        system_msg(),
        {"role": "user", "content": "LEFT RECORDS:\n\n" + left},
        {"role": "user", "content": "RIGHT RECORDS:\n\n" + right},
        {"role": "user", "content": task},
    ]


def join_1xj_schema(j: int):
    return {
        "type": "object",
        "properties": {
            "matches": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": j}},
            "done": {"type": "boolean"},
        },
        "required": ["matches", "done"],
        "additionalProperties": False,
    }


def join_kxj_schema(k: int, j: int):
    return {
        "type": "object",
        "properties": {
            "pairs": {
                "type": "array",
                "items": {
                    "type": "array",
                    "prefixItems": [
                        {"type": "string", "enum": [f"L{i + 1}" for i in range(k)]},
                        {"type": "string", "enum": [f"R{i + 1}" for i in range(j)]},
                    ],
                    "minItems": 2, "maxItems": 2,
                },
            },
            "done": {"type": "boolean"},
        },
        "required": ["pairs", "done"],
        "additionalProperties": False,
    }


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
