"""Regression tests for the optional frequency pass. No corpus files required."""
from collections import Counter
import unittest

if __package__:
    from .resolve import choose, resolve
else:
    from resolve import choose, resolve


class FrequencyResolutionTests(unittest.TestCase):
    def test_support_floor_and_inclusive_share(self):
        self.assertEqual(choose({"a": 4, "b": 0}), (None, "too_few"))
        self.assertEqual(choose({"a": 5, "b": 1}), ("a", "resolved"))
        self.assertEqual(choose({"a": 2, "b": 8}), ("b", "resolved"))

    def test_unseen_tied_or_close(self):
        for votes in [(0, 0), (6, 6), (79, 21), (21, 79)]:
            self.assertIsNone(choose(dict(enumerate(votes)))[0])

    def test_all_competitors_count(self):
        self.assertIsNone(choose({"a": 8, "b": 2, "c": 1})[0])

    def test_repeated_tags_cannot_break_a_tie(self):
        records = [("looked", ("look", "ed"), "look")] * 10
        records.append(("looked", ("looke", "d"), "looke"))
        output, audit = resolve({}, Counter(looked=90, look=20, looke=20), records)
        self.assertFalse(output)
        self.assertEqual(len(audit), 2)
        self.assertEqual([row[4:7] for row in audit], [(20, 40, 0), (20, 40, 0)])

    def test_base_frequency_and_existing_pieces(self):
        records = [("refilled", ("refill", "ed"), "refill"),
                   ("refilled", ("refille", "d"), "refille")]
        existing = {"refill": ("re", "fill")}
        hits = Counter(refilled=1, refill=20, refille=2)
        result, audit = resolve(existing, hits, records)
        self.assertEqual(result["refilled"], ("re", "fill", "ed"))
        self.assertEqual(resolve(existing, hits, reversed(records)), (result, audit))
        self.assertNotIn("refilled", existing)

    def test_frozen_protected_absent_and_unambiguous(self):
        records = [("looked", ("look", "ed"), "look"),
                   ("looked", ("looke", "d"), "looke"),
                   ("fallen", ("fall", "en"), "fall"),
                   ("fallen", ("fal", "len"), "fal"),
                   ("helped", ("help", "ed"), "help"),
                   ("helped", ("helpe", "d"), "helpe"),
                   ("walked", ("walk", "ed"), "walk")]
        existing = {"looked": ("looke", "d")}
        hits = Counter(looked=1, look=30, fallen=2, fall=40, help=50, walked=3, walk=60)
        self.assertEqual(resolve(existing, hits, records), (existing, []))


if __name__ == "__main__":
    unittest.main()
