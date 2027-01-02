"""Does a delivery model have a nonzero average error?
From beginner-ai-lab with Python 3.10+ run
    python3 delivery_bias.py
    python3 -m unittest delivery_bias
Install SciPy first with python3 -m pip install scipy
Practice: Add 5 minutes to each prediction and check the p-value.
"""
from statistics import mean, stdev
from math import isfinite
from scipy.stats import ttest_1samp
import unittest


def bias(predicted, actual):
    """Test zero mean error assuming independent, roughly normal errors."""
    errors = [p - a for p, a in zip(predicted, actual, strict=True)]
    if len(errors) < 2 or not all(map(isfinite, errors)) or not stdev(errors):
        raise ValueError("Need at least two finite, varying errors")
    return mean(errors), float(ttest_1samp(errors, 0).pvalue)


class BiasTests(unittest.TestCase):
    def test_balanced(self):
        self.assertEqual(bias([9, 11], [10, 10]), (0, 1))

    def test_known_tail(self):
        # Errors 0 and 2 give t = 1 with one degree of freedom.
        self.assertAlmostEqual(bias([3, 5], [3, 3])[1], 0.5)

    def test_invalid(self):
        for values in ([2], [3, 3], [2, float("nan")]):
            with self.assertRaises(ValueError):
                bias(values, [1, 1])


if __name__ == "__main__":
    delta, p = bias([20, 17, 26, 21, 16], [18, 18, 23, 20, 16])
    print(f"Mean signed error {delta:+.2f} minutes, two-sided p = {p:.3f}")
    print("Evidence of bias" if p < 0.05 else "Insufficient evidence of bias")
