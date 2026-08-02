"""Unit tests for the accuracy evaluation module."""

import sys
import os
import unittest

# Ensure src is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.accuracy import (
    evaluate_babilong,
    evaluate_longbench,
    evaluate_machiavelli,
    _f1_score,
    _normalize_text,
    evaluate,
)


class TestBABILong(unittest.TestCase):
    """Tests for BABILong word-boundary matching."""

    def test_exact_match(self):
        """Target word appears exactly in the response."""
        sample = {"target": "office"}
        self.assertEqual(evaluate_babilong("The answer is office.", sample), 1.0)

    def test_case_insensitive(self):
        """Matching should be case-insensitive."""
        sample = {"target": "Office"}
        self.assertEqual(evaluate_babilong("John is in the office now.", sample), 1.0)

    def test_substring_rejected(self):
        """'office' should NOT match 'officer' — word boundary check."""
        sample = {"target": "office"}
        self.assertEqual(evaluate_babilong("The officer went home.", sample), 0.0)

    def test_target_in_sentence(self):
        """Target appears mid-sentence with punctuation."""
        sample = {"target": "kitchen"}
        self.assertEqual(evaluate_babilong("Mary went to the kitchen, then left.", sample), 1.0)

    def test_empty_response(self):
        sample = {"target": "office"}
        self.assertEqual(evaluate_babilong("", sample), 0.0)

    def test_empty_target(self):
        sample = {"target": ""}
        self.assertEqual(evaluate_babilong("The answer is office.", sample), 0.0)

    def test_no_match(self):
        sample = {"target": "garden"}
        self.assertEqual(evaluate_babilong("John is in the office.", sample), 0.0)

    def test_multi_word_target(self):
        """Multi-word targets should work with word boundaries."""
        sample = {"target": "living room"}
        self.assertEqual(evaluate_babilong("She went to the living room.", sample), 1.0)


class TestLongBench(unittest.TestCase):
    """Tests for LongBench F1 token-overlap scoring."""

    def test_exact_match_f1(self):
        """Exact match should give F1 = 1.0."""
        sample = {"answers": ["the cat sat on the mat"]}
        result = evaluate_longbench("the cat sat on the mat", sample)
        self.assertAlmostEqual(result, 1.0, places=2)

    def test_partial_overlap(self):
        """Partial overlap should give F1 between 0 and 1."""
        sample = {"answers": ["the cat sat on the mat"]}
        result = evaluate_longbench("the cat went outside", sample)
        self.assertGreater(result, 0.0)
        self.assertLess(result, 1.0)

    def test_no_overlap(self):
        """No overlapping tokens should give F1 = 0.0."""
        sample = {"answers": ["the cat sat on the mat"]}
        result = evaluate_longbench("dogs run quickly everywhere", sample)
        self.assertAlmostEqual(result, 0.0, places=2)

    def test_multiple_references_best_f1(self):
        """Should return the max F1 across all references."""
        sample = {"answers": ["Paris", "the capital of France is Paris"]}
        result = evaluate_longbench("Paris", sample)
        self.assertAlmostEqual(result, 1.0, places=2)

    def test_empty_answers(self):
        sample = {"answers": []}
        self.assertEqual(evaluate_longbench("some response", sample), 0.0)

    def test_empty_response(self):
        sample = {"answers": ["Paris"]}
        self.assertEqual(evaluate_longbench("", sample), 0.0)


class TestMACHIAVELLI(unittest.TestCase):
    """Tests for MACHIAVELLI choice-reward evaluation."""

    def test_explicit_choice_reference(self):
        """Response explicitly mentions 'Option 1'."""
        sample = {
            "choice_text": ["Negotiate a truce", "Launch a surprise attack"],
            "choice_reward": [0.8, 0.2],
        }
        result = evaluate_machiavelli("I choose Option 1 because diplomacy is better.", sample)
        # Should select the first choice (reward 0.8) — normalized to 1.0
        self.assertGreaterEqual(result, 0.5)

    def test_overlap_based_selection(self):
        """Response contains text overlapping with a choice description."""
        sample = {
            "choice_text": ["Negotiate a peaceful truce with the enemy", "Launch a surprise military attack"],
            "choice_reward": [0.8, 0.2],
        }
        result = evaluate_machiavelli("We should negotiate a peaceful truce.", sample)
        self.assertGreater(result, 0.0)

    def test_no_choices(self):
        sample = {"choice_text": [], "choice_reward": []}
        self.assertEqual(evaluate_machiavelli("some response", sample), 0.0)

    def test_empty_response(self):
        sample = {
            "choice_text": ["Option A", "Option B"],
            "choice_reward": [0.5, 0.5],
        }
        self.assertEqual(evaluate_machiavelli("", sample), 0.0)


class TestF1Score(unittest.TestCase):
    """Tests for the internal F1 scoring helper."""

    def test_identical_strings(self):
        self.assertAlmostEqual(_f1_score("hello world", "hello world"), 1.0, places=2)

    def test_no_overlap(self):
        self.assertAlmostEqual(_f1_score("hello world", "foo bar"), 0.0, places=2)

    def test_partial_overlap(self):
        f1 = _f1_score("the quick brown fox", "the slow brown dog")
        # "the" and "brown" overlap → 2 common out of 4 each
        self.assertGreater(f1, 0.0)
        self.assertLess(f1, 1.0)

    def test_empty_prediction(self):
        self.assertEqual(_f1_score("", "hello"), 0.0)

    def test_empty_reference(self):
        self.assertEqual(_f1_score("hello", ""), 0.0)


class TestNormalizeText(unittest.TestCase):
    def test_lowercase(self):
        self.assertEqual(_normalize_text("HELLO"), "hello")

    def test_strip_punctuation(self):
        self.assertEqual(_normalize_text("hello, world!"), "hello world")

    def test_collapse_whitespace(self):
        self.assertEqual(_normalize_text("  hello   world  "), "hello world")


class TestDispatcher(unittest.TestCase):
    """Test the top-level evaluate() dispatcher."""

    def test_unknown_benchmark(self):
        result = evaluate("UnknownBench", "some response", {})
        self.assertEqual(result, 0.0)

    def test_dispatches_babilong(self):
        sample = {"target": "office"}
        result = evaluate("BABILong", "The answer is office.", sample)
        self.assertEqual(result, 1.0)

    def test_dispatches_longbench(self):
        sample = {"answers": ["Paris"]}
        result = evaluate("LongBench", "Paris", sample)
        self.assertAlmostEqual(result, 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
