"""Prompt, output schema and answer parser for block operators.

A block operator evaluates several rows in one LLM call (see
BLOCK_OPERATORS.md, M1 decisions). These are plain functions with no model,
scheduler or tokenizer state, so they can be unit-tested on their own and
changed between experiments without touching the scheduler.

Row IDs in a block are the rows' positions 1..k, never `ctx.state.idx`:
`idx` isn't unique after a join (CartesianProduct gives children -1, and
IndexedCartesianProduct copies the parent's).
"""
import json
import re

from .prompt_utils import get_system_prompt

# Output budget per row. A row's answer in the keys format is `"12":false,`,
# about 5-6 tokens with xgrammar's whitespace-free JSON; 8 leaves headroom.
# The margin covers the braces. 8 * k + 16 never truncated an answer at
# block sizes 8-32 on Llama 3.2 3B.
MAX_TOKENS_PER_ROW = 8
MAX_TOKENS_MARGIN = 16


def block_filter_prompt(instruction, row_texts):
    """Chat messages asking for one boolean per row.

    Layout: system prompt, then ONE user message with the condition first,
    the numbered rows, and a short closing ask.

    The condition comes before the rows, unlike Kalypso's per-row prompts
    (row first, task last). Rows-first exists so that a row's prefix is reused
    by its next operator, but a block prompt is never reused by the per-row
    maps (M1 decision 5). Condition-first instead lets every block
    of the query share the system prompt + condition as a cached prefix, and
    it is the layout the keys format was measured with. The block size k only
    appears in the closing ask, so it doesn't break that shared prefix.
    """
    rows = "\n".join(
        f"ROW {position}:\n{text.strip()}\n"
        for position, text in enumerate(row_texts, start=1)
    )
    k = len(row_texts)
    content = (
        "TASK:\n"
        "You will be presented with a filter condition and a list of numbered rows. "
        "Decide for each row, on its own, whether it satisfies the condition. "
        "Do not let one row influence the decision for another.\n"
        f"Condition:{instruction}\n\n"
        "ROWS:\n"
        f"{rows}\n"
        "ANSWER:\n"
        f"Return a JSON object with one key per row number, \"1\" to \"{k}\". "
        "Each value is true if that row satisfies the condition, false otherwise.\n"
    )
    return get_system_prompt() + [{"role": "user", "type": "text", "content": content}]


def block_answer_schema(k):
    """JSON schema for `{"1": bool, ..., "k": bool}`: every key required, no others.

    Enforced by vLLM structured outputs (xgrammar), so the model can't skip,
    repeat or invent a row ID. The server must run with
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}':
    without it, schemas with 5+ keys run on emitting whitespace until max_tokens.
    """
    keys = [str(position) for position in range(1, k + 1)]
    return {
        "type": "object",
        "properties": {key: {"type": "boolean"} for key in keys},
        "required": keys,
        "additionalProperties": False,
    }


def block_max_tokens(k):
    return MAX_TOKENS_PER_ROW * k + MAX_TOKENS_MARGIN


# =============================================================================
# M2 formats: plain-text replies ending in DONE, and conversations that grow
# across operators.
#
# Design note: BLOCK_OPERATORS.md, §3 (fixed blocks continue
# as a conversation), §5 (layout rule) and §8 (formats, dead rows, parsing).
# Everything below is plain functions on strings and message lists: no model,
# tokenizer or scheduler state, so it can be unit-tested on its own.
#
# Why not the M1 keys format above (kept only to reproduce M1). It writes
# ~5 output tokens for EVERY row, generated one after another, and needs
# xgrammar. M1 measured it as a negative result. Asking only for
# the passing rows makes the filter's output grow with selectivity instead of
# block size.
#
# The DONE marker. Without a schema, a reply that just stops can't be told
# apart from "every other row is false". So every reply must end with DONE:
# an unlisted row counts as false only when DONE is there (the guard against
# silent omissions that ruled out a plain passing-IDs list).
#
# How a block's conversation grows (§3, §5). The FIRST block operator of a
# block writes one user message: its condition first, then the numbered rows,
# then the answer format. Every LATER block operator appends the previous
# answer and a new user message that names only the live rows and repeats
# its full instruction and answer format:
#
#   [system][user: cond 1 + rows 1..k + ask 1]
#   [system][user: cond 1 + rows 1..k + ask 1][assistant: ans 1][user: rows 2, 4 only: cond 2 + ask 2]
#
# Nothing is ever removed or moved, so each call's prompt starts with the
# previous call's whole prompt and vLLM's prefix cache serves it. Dead rows
# stay in the first message as text; they are never asked about again and the
# parsers ignore their numbers (§8).
#
# Row numbers are the rows' positions in the block (1..k), fixed for the
# block's whole life, never `ctx.state.idx` (not unique after a join).
# =============================================================================

END = "DONE"
NONE_WORD = "NONE"

FILTER = "filter"
MAP = "map"

# Output budget for selection replies (filter, join): a listed number plus
# its separator is ~2 tokens; 4 per row that could be listed leaves headroom,
# The margin covers DONE, NONE and stray whitespace.
SELECT_TOKENS_PER_ROW = 4
SELECT_TOKENS_MARGIN = 16
# Map replies: "Row <n>: " is ~4 tokens on top of the answer itself; the
# answer's own budget per row comes from the map (BlockSemMap).
MAP_LINE_OVERHEAD = 4
MAP_TOKENS_MARGIN = 16

_TASK_TEXT = {
    FILTER: (
        "You will be presented with a filter condition and a list of numbered rows. "
        "Decide for each row, on its own, whether it satisfies the condition. "
        "Do not let one row influence the decision for another."
    ),
    MAP: (
        "You will be presented with a mapping instruction and a list of numbered rows. "
        "Apply the instruction to each row separately and answer separately for EVERY row. "
        "Do not let one row influence the answer for another."
    ),
}
_INSTRUCTION_LABEL = {FILTER: "Condition", MAP: "Map Instruction"}

_SELECT_ASK = (
    "List the numbers of the {what} that satisfy the condition, separated by commas, "
    f"then write {END} on its own line. If none does, write {NONE_WORD} and then {END}. "
    "Write nothing else."
)
_MAP_ASK = (
    "Write exactly one line per {noun}, in order, of the form '{Noun} <{noun} number>: <answer>', "
    f"then write {END} on its own line. Write nothing else."
)


def _ask(kind, noun="row"):
    """The answer format. `noun` is "row" for ordinary blocks and "candidate"
    for a block that came out of a 1x j join (its rows are the candidates)."""
    if kind == FILTER:
        return _SELECT_ASK.format(what=noun + "s")
    return _MAP_ASK.format(noun=noun, Noun=noun.capitalize())


def _format_ids(ids):
    """[2, 4, 7] -> '2, 4 and 7'."""
    ids = [str(i) for i in ids]
    return ids[0] if len(ids) == 1 else ", ".join(ids[:-1]) + " and " + ids[-1]


def rows_turn(kind, instruction, row_texts):
    """The user message of the FIRST block operator of a block (§5).

    Layout: task description and condition first, then the numbered rows,
    then the answer format. Everything before the rows is identical for every
    block of this operator, so all blocks share it in the prefix cache. The
    block size appears nowhere before the rows, so blocks of different sizes
    share it too.
    """
    rows = "\n\n".join(
        f"[Row {position}]\n{text.strip()}"
        for position, text in enumerate(row_texts, start=1)
    )
    content = (
        "TASK:\n"
        f"{_TASK_TEXT[kind]}\n"
        f"{_INSTRUCTION_LABEL[kind]}: {instruction}\n\n"
        "ROWS:\n"
        f"{rows}\n\n"
        "ANSWER:\n"
        f"{_ask(kind)}\n"
    )
    return {"role": "user", "type": "text", "content": content}


def continuation_turn(kind, instruction, live_ids, noun="row"):
    """The user message of a LATER block operator on the same block (§3).

    It names only the live rows, says to ignore the others, and repeats the
    full task, instruction and answer format, so the model doesn't have to
    carry anything over from the earlier questions in the conversation
    (accuracy risk noted in §5: earlier conditions and dead rows stay in the
    context).
    """
    ids = _format_ids(live_ids)
    content = (
        f"NEXT TASK, for {noun}s {ids} above only (ignore every other {noun}):\n"
        f"{_TASK_TEXT[kind].replace('rows', noun + 's').replace('row', noun)}\n"
        f"{_INSTRUCTION_LABEL[kind]}: {instruction}\n\n"
        "ANSWER:\n"
        f"{_ask(kind, noun)}\n"
    )
    return {"role": "user", "type": "text", "content": content}


def join_turn(instruction, candidate_texts):
    """The user message of a 1×j block join (§1 and §8).

    The pair's history (the left row's own conversation, contract first, as
    Kalypso builds join pairs) comes before this message, so it's served from
    the prefix cache and shared by every block of the same left row. This
    message adds the condition, the j numbered right rows and the answer
    format.
    """
    candidates = "\n\n".join(
        f"[Candidate {position}]\n{text.strip()}"
        for position, text in enumerate(candidate_texts, start=1)
    )
    content = (
        "TASK:\n"
        "You will be presented with a condition and a list of numbered candidates. "
        "Decide for each candidate, on its own, whether the context above and that "
        "candidate together satisfy the condition.\n"
        f"Condition: {instruction}\n\n"
        "CANDIDATES:\n"
        f"{candidates}\n\n"
        "ANSWER:\n"
        f"{_SELECT_ASK.format(what='candidates')}\n"
    )
    return {"role": "user", "type": "text", "content": content}


def continue_conversation(conversation, answer_text, next_turn):
    """The next call's prompt: the previous prompt, its answer, the next turn.

    Returns a new list; the previous prompt is never changed, so it stays an
    exact prefix of the new one (the property the prefix cache needs).
    """
    return list(conversation) + [
        {"role": "assistant", "content": answer_text},
        next_turn,
    ]


def select_max_tokens(n_rows):
    """Output budget for a filter or join reply over n_rows rows."""
    return SELECT_TOKENS_PER_ROW * n_rows + SELECT_TOKENS_MARGIN


def map_max_tokens(n_rows, answer_tokens_per_row):
    """Output budget for a map reply over n_rows rows."""
    return (answer_tokens_per_row + MAP_LINE_OVERHEAD) * n_rows + MAP_TOKENS_MARGIN


_END_RE = re.compile(rf"\b{END}\b")
_NONE_RE = re.compile(rf"\b{NONE_WORD}\b")
_NUMBER_RE = re.compile(r"\d+")


def _split_at_end(text, truncated):
    """(body, complete): the reply before DONE, and whether it was complete.

    complete is True when DONE is present. Without DONE:
      - cut off by max_tokens (`truncated`): the body is everything written,
        and the caller keeps only what was finished before the cut;
      - not cut off: the model stopped without following the format, so the
        caller distrusts the whole reply (same policy as M1's parser for an
        invalid reply that wasn't cut off).
    """
    text = text or ""
    match = _END_RE.search(text)
    if match:
        return text[: match.start()], True
    return (text, False) if truncated else (None, False)


def parse_selection(text, ids, truncated=False):
    """Parse a filter or join reply. Returns {id: True | False | None}.

    `ids` are the numbers that were asked about (the live rows, or the
    candidates). Rules (§8):
      - a listed number in `ids` is True; numbers not in `ids` (dead rows,
        out of range) are ignored;
      - with DONE: every unlisted id is False; NONE with no listed id makes
        all False; NONE together with listed ids is contradictory, so all None;
      - without DONE, cut off: listed numbers finished before the cut are True
        (the last number is dropped if nothing follows it, since "1" may be the
        start of "12"); every other id is None, to be recovered;
      - without DONE, not cut off: all None.
    Listing an id twice is harmless here (it still means "passes").
    """
    ids = list(ids)
    body, complete = _split_at_end(text, truncated)
    if body is None:
        return {i: None for i in ids}

    matches = list(_NUMBER_RE.finditer(body))
    if not complete and matches and matches[-1].end() == len(body.rstrip()) \
            and len(body.rstrip()) == len(body):
        # Cut off right after a number: it may be incomplete.
        matches = matches[:-1]
    listed = {int(m.group()) for m in matches} & set(ids)

    if complete:
        if _NONE_RE.search(body):
            if listed:
                return {i: None for i in ids}
            return {i: False for i in ids}
        return {i: (i in listed) for i in ids}
    return {i: (True if i in listed else None) for i in ids}


_LINE_RE = re.compile(r"^\s*(?:row|note|candidate)?\s*(\d+)\s*[:.)\-]\s*(.*?)\s*$", re.IGNORECASE)


def parse_lines(text, ids, truncated=False):
    """Parse a map reply. Returns {id: answer string | None}.

    Expected: one 'Row <n>: <answer>' line per asked id, then DONE (§8).
      - lines for numbers not in `ids` are ignored; other lines are ignored;
      - an empty answer is None;
      - an id with two different answers is None (we can't tell which one the
        model meant); the same answer twice is kept;
      - without DONE, cut off: the last line is dropped (it may be cut off
        mid-answer) and the lines before it are kept;
      - without DONE, not cut off: all None.
    Missing ids are None: a map has no "default" answer.
    Known limit: an answer that itself spans several lines keeps only its
    first line.
    """
    ids = list(ids)
    body, complete = _split_at_end(text, truncated)
    if body is None:
        return {i: None for i in ids}

    lines = body.splitlines()
    if not complete and lines:
        lines = lines[:-1]

    answers = {}
    conflicted = set()
    allowed = set(ids)
    for line in lines:
        match = _LINE_RE.match(line)
        if not match:
            continue
        number, answer = int(match.group(1)), match.group(2)
        if number not in allowed or not answer:
            continue
        if number in answers and answers[number] != answer:
            conflicted.add(number)
        answers[number] = answer
    return {i: (None if i in conflicted else answers.get(i)) for i in ids}


# One complete `"<id>": <bool>` pair, for salvaging a cut-off answer.
_PAIR = re.compile(r'"(\d+)"\s*:\s*(true|false)\b')


def parse_block_answer(text, k, truncated=False):
    """Map the model's reply to a list of k answers: True, False, or None.

    None means the row has no usable answer and must be recovered (re-asked
    on its own). With the schema enforced this only happens when the reply
    was cut off by max_tokens or isn't valid JSON, but the parser doesn't
    rely on the schema:
      - IDs outside 1..k are ignored;
      - a value that isn't a JSON boolean counts as no answer;
      - an ID that appears twice counts as no answer, since we can't tell
        which value the model meant (json.loads would silently keep the last).

    If the reply was cut off (`truncated`, i.e. finish_reason == "length"),
    the pairs completed before the cut are kept. The grammar only lets the
    model write a valid prefix of the schema, so those pairs are as reliable
    as a complete reply; only the rows after the cut need recovery. An
    invalid reply that was NOT cut off is distrusted as a whole.
    """
    answers = [None] * k

    def record(pairs):
        seen = set()
        duplicated = set()
        for key, value in pairs:
            if key in seen:
                duplicated.add(key)
            seen.add(key)
            if not (isinstance(key, str) and key.isdigit()):
                continue
            position = int(key)
            if 1 <= position <= k and isinstance(value, bool):
                answers[position - 1] = value
        for key in duplicated:
            if key.isdigit() and 1 <= int(key) <= k:
                answers[int(key) - 1] = None

    try:
        # object_pairs_hook sees every pair, including duplicates, in order.
        parsed = json.loads(text or "", object_pairs_hook=lambda pairs: pairs)
    except json.JSONDecodeError:
        if truncated:
            record((key, value == "true") for key, value in _PAIR.findall(text or ""))
        return answers

    # A top-level list of pairs means the reply was a JSON object; anything
    # else (an array, a bare value) has no row answers.
    if isinstance(parsed, list) and all(
        isinstance(item, tuple) and len(item) == 2 for item in parsed
    ):
        record(parsed)
    return answers
