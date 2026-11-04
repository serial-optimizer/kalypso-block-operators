"""Unit tests for the M2 block formats (step 1 of
BLOCK_OPERATORS.md: §3, §5, §8; sem_ops/block_prompt.py).

Plain functions only: prompt builders, the conversation that grows across
operators, and the DONE-terminated parsers. No scheduler, model or server.

Run (unittest, not pytest; see test_block_filter.py):

    python tests/kalypso/test_block_formats.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_block_filter as base  # noqa: E402,F401  (loads Kalypso from this repo)

from vllm.kalypso.sem_ops import block_prompt as bp  # noqa: E402
from vllm.kalypso.sem_ops.prompt_utils import get_system_prompt  # noqa: E402

COND = "The note contains a medical error."
MAP_INSTR = "Identify the numbered sentence that contains the medical error."


def render(messages):
    """A stand-in for the chat template: what matters is that a prefix of the
    message list renders to a prefix of the text."""
    return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)


class LayoutTests(unittest.TestCase):

    def test_first_turn_puts_condition_before_rows_and_ask_last(self):
        content = bp.rows_turn(bp.FILTER, COND, ["alpha", "beta"])["content"]
        order = [content.index(s) for s in
                 (COND, "[Row 1]\nalpha", "[Row 2]\nbeta", "ANSWER:", bp.END)]
        self.assertEqual(order, sorted(order))

    def test_blocks_of_one_operator_share_everything_before_the_rows(self):
        # §5: every block of the operator (any size) shares the prefix up to
        # its first row, so the prefix cache serves the condition to all.
        a = bp.rows_turn(bp.FILTER, COND, ["x"] * 4)["content"]
        b = bp.rows_turn(bp.FILTER, COND, ["y"] * 16)["content"]
        shared = a[: a.index("[Row 1]")]
        self.assertTrue(b.startswith(shared))
        self.assertNotIn("4", shared)
        self.assertNotIn("16", shared)

    def test_continuation_keeps_the_previous_prompt_as_an_exact_prefix(self):
        # §3: the property the whole fixed-block design rests on.
        first = get_system_prompt() + [bp.rows_turn(bp.FILTER, COND, ["r1", "r2", "r3"])]
        second = bp.continue_conversation(first, "1, 3\nDONE",
                                          bp.continuation_turn(bp.MAP, MAP_INSTR, [1, 3]))
        third = bp.continue_conversation(second, "Row 1: 2\nRow 3: 5\nDONE",
                                         bp.continuation_turn(bp.FILTER, COND, [3]))
        self.assertEqual(second[: len(first)], first)
        self.assertEqual(third[: len(second)], second)
        self.assertTrue(render(third).startswith(render(second)))
        self.assertTrue(render(second).startswith(render(first)))
        # The previous prompt object itself is untouched.
        self.assertEqual(len(first), 2)

    def test_continuation_names_only_live_rows_and_repeats_the_format(self):
        turn = bp.continuation_turn(bp.MAP, MAP_INSTR, [2, 4, 7])["content"]
        self.assertIn("rows 2, 4 and 7 above only", turn)
        self.assertIn(MAP_INSTR, turn)
        self.assertIn("'Row <row number>: <answer>'", turn)
        self.assertIn(bp.END, turn)

    def test_join_turn_numbers_candidates_after_the_condition(self):
        content = bp.join_turn("entails", ["h one", "h two"])["content"]
        order = [content.index(s) for s in
                 ("entails", "[Candidate 1]\nh one", "[Candidate 2]\nh two", bp.END)]
        self.assertEqual(order, sorted(order))

    def test_budgets(self):
        self.assertEqual(bp.select_max_tokens(16), 80)
        self.assertEqual(bp.map_max_tokens(4, 12), 80)


class SelectionParserTests(unittest.TestCase):
    IDS = [1, 2, 3, 4]

    def test_listed_rows_pass_unlisted_fail_with_done(self):
        self.assertEqual(bp.parse_selection("2, 4\nDONE", self.IDS),
                         {1: False, 2: True, 3: False, 4: True})

    def test_none_means_all_false(self):
        self.assertEqual(bp.parse_selection("NONE\nDONE", self.IDS),
                         {1: False, 2: False, 3: False, 4: False})

    def test_none_with_listed_rows_is_contradictory(self):
        self.assertEqual(bp.parse_selection("2, NONE\nDONE", self.IDS),
                         {i: None for i in self.IDS})

    def test_numbers_not_asked_about_are_ignored(self):
        # Dead row 3 and out-of-range 9 are not in ids; rows 2 and 4 are live.
        self.assertEqual(bp.parse_selection("3, 4, 9\nDONE", [2, 4]),
                         {2: False, 4: True})

    def test_repeated_number_still_passes(self):
        self.assertEqual(bp.parse_selection("2, 2\nDONE", self.IDS)[2], True)

    def test_free_wording_around_numbers(self):
        self.assertEqual(bp.parse_selection("Rows 1 and 3.\nDONE", self.IDS),
                         {1: True, 2: False, 3: True, 4: False})

    def test_no_done_and_not_cut_off_is_all_unanswered(self):
        # Without DONE an unlisted row can't be called false (RQ1's silent
        # omissions).
        self.assertEqual(bp.parse_selection("2, 4", self.IDS),
                         {i: None for i in self.IDS})

    def test_cut_off_keeps_finished_numbers_and_drops_a_trailing_one(self):
        # "1" may be the start of "12": dropped. 2 and 3 were finished.
        result = bp.parse_selection("2, 3, 1", self.IDS, truncated=True)
        self.assertEqual(result, {1: None, 2: True, 3: True, 4: None})

    def test_cut_off_after_a_separator_keeps_the_last_number(self):
        result = bp.parse_selection("2, 3, ", self.IDS, truncated=True)
        self.assertEqual(result, {1: None, 2: True, 3: True, 4: None})

    def test_empty_reply(self):
        self.assertEqual(bp.parse_selection("", self.IDS), {i: None for i in self.IDS})
        self.assertEqual(bp.parse_selection(None, self.IDS), {i: None for i in self.IDS})


class LineParserTests(unittest.TestCase):
    IDS = [2, 4]

    def test_one_line_per_row(self):
        self.assertEqual(bp.parse_lines("Row 2: 5\nRow 4: 1\nDONE", self.IDS),
                         {2: "5", 4: "1"})

    def test_note_label_and_other_separators(self):
        self.assertEqual(bp.parse_lines("Note 2 - 5\n4) 1\nDONE", self.IDS),
                         {2: "5", 4: "1"})

    def test_missing_row_is_unanswered_even_with_done(self):
        self.assertEqual(bp.parse_lines("Row 2: 5\nDONE", self.IDS), {2: "5", 4: None})

    def test_dead_and_unknown_rows_are_ignored(self):
        self.assertEqual(bp.parse_lines("Row 1: 9\nRow 2: 5\nRow 4: 1\nDONE", self.IDS),
                         {2: "5", 4: "1"})

    def test_conflicting_answers_are_unanswered_same_answer_is_kept(self):
        self.assertEqual(bp.parse_lines("Row 2: 5\nRow 2: 6\nRow 4: 1\nRow 4: 1\nDONE",
                                        self.IDS),
                         {2: None, 4: "1"})

    def test_empty_answer_is_unanswered(self):
        self.assertEqual(bp.parse_lines("Row 2:\nRow 4: 1\nDONE", self.IDS),
                         {2: None, 4: "1"})

    def test_cut_off_drops_the_last_line(self):
        self.assertEqual(bp.parse_lines("Row 2: The patient was given amox", self.IDS,
                                        truncated=True),
                         {2: None, 4: None})
        self.assertEqual(bp.parse_lines("Row 2: 5\nRow 4: The pat", self.IDS,
                                        truncated=True),
                         {2: "5", 4: None})

    def test_no_done_and_not_cut_off_is_all_unanswered(self):
        self.assertEqual(bp.parse_lines("Row 2: 5\nRow 4: 1", self.IDS),
                         {2: None, 4: None})


if __name__ == "__main__":
    unittest.main(verbosity=2)
