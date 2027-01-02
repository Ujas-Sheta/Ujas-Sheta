"""How reliable are ten correct guesses?
From beginner-ai-lab with Python 3.10+ run
    python3 wilson_accuracy.py
    python3 -m unittest wilson_accuracy
Practice: Compare 10/10 with 100/100. Which lower bound is higher?
"""
from math import sqrt
from statistics import NormalDist
import unittest


def wilson(correct, total):
    """Approximate 95% Wilson interval for independent binary results."""
    if type(total) != int or type(correct) != int or total <= 0 or not 0 <= correct <= total:
        raise ValueError("Provide valid whole counts and at least one trial")
    p = correct / total
    z = NormalDist().inv_cdf(0.975)
    scale = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / scale
    radius = z * sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / scale
    return (0 if correct == 0 else centre - radius,
            1 if correct == total else centre + radius)


class AccuracyTests(unittest.TestCase):
    def test_perfect(self):
        self.assertAlmostEqual(wilson(10, 10)[0], 0.72247, places=5)

    def test_symmetry(self):
        self.assertAlmostEqual(wilson(0, 10)[1], 1 - wilson(10, 10)[0])

    def test_invalid(self):
        for pair in [(0, 0), (4, 3), (-1, 5), (1.5, 2)]:
            with self.assertRaises(ValueError):
                wilson(*pair)


if __name__ == "__main__":
    for n in (10, 100):
        low, high = wilson(n, n)
        print(f"{n}/{n} correct, 95% interval {low:.1%} to {high:.1%}")
