"""Compare two classifiers on the same fictional support tickets.
From beginner-ai-lab with Python 3.10+ run
    python3 paired_classifiers.py
    python3 -m unittest paired_classifiers
Practice: Add 20 tickets both models get right. Does the p-value move?
"""
from math import comb
import unittest


def paired_test(first, second):
    """Exact two-sided McNemar test on paired correctness flags.

    Assume independent tickets and equally likely winners on disagreements
    under the null. A large p-value cannot prove the models are equal.
    """
    if not first or len(first) != len(second):
        raise ValueError("Match the same tickets in the same order")
    wins = losses = 0
    for a, b in zip(first, second):
        if a not in (0, 1) or b not in (0, 1):
            raise ValueError("Use 1 for correct and 0 for incorrect")
        wins += int(a > b)
        losses += int(a < b)
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return wins, losses, min(1, 2 * tail / 2**n)


class PairTests(unittest.TestCase):
    def test_one_sided_wins(self):
        self.assertEqual(paired_test([1]*6, [0]*6), (6, 0, 0.03125))

    def test_ties(self):
        self.assertEqual(paired_test([1], [1]), (0, 0, 1))
        self.assertEqual(paired_test([1, 0], [0, 1]), (1, 1, 1))

    def test_invalid(self):
        for a in ([], [2], [1, 0]):
            with self.assertRaises(ValueError):
                paired_test(a, [1])


if __name__ == "__main__":
    new = [1, 1, 1, 1, 1, 0, 1, 0]
    old = [0, 0, 0, 0, 1, 1, 1, 0]
    print("New wins, old wins, p-value", paired_test(new, old))
