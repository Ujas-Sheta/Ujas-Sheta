"""How much can a test set's accuracy vary under resampling?
From beginner-ai-lab with Python 3.10+ run
    python3 accuracy_bootstrap.py
    python3 -m unittest accuracy_bootstrap
Practice: Repeat the sample five times and compare interval widths.
Duplicated rows do not give you new independent evidence.
"""
from random import Random
from statistics import mean
import unittest


def interval(hits, draws=2000, seed=7):
    """Approximate 90% percentile bootstrap interval for independent cases."""
    if not hits or any(x not in (0, 1) for x in hits) or draws < 20:
        raise ValueError("Use binary outcomes and at least 20 draws")
    rng = Random(seed)
    scores = sorted(mean(rng.choices(hits, k=len(hits))) for _ in range(draws))
    tail = draws // 20
    return scores[tail], scores[-tail - 1]


class AccuracyTests(unittest.TestCase):
    def test_constant(self):
        self.assertEqual(interval([1, 1], 20), (1, 1))

    def test_mixed(self):
        low, high = interval([0, 1], 200)
        self.assertEqual((low, high), (0, 1))

    def test_invalid(self):
        for hits in ([], [2]):
            with self.assertRaises(ValueError):
                interval(hits)


if __name__ == "__main__":
    correct = [1, 1, 0, 1, 1, 0, 1, 1, 1, 1]
    print("Accuracy", mean(correct), "Bootstrap range", interval(correct))
    print("Small samples can miss important kinds of mistakes.")
