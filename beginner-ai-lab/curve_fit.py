"""Can a straight line follow a curve? All observations are synthetic.

From beginner-ai-lab run
    python3 -m pip install numpy
    python3 curve_fit.py
    python3 -m unittest curve_fit

Practice
    Replace x ** 3 with x ** 2 in the demo. Which is the lowest
    degree that predicts the missing points accurately?
"""
import unittest
import numpy as np


def compare(x, y):
    """Fit even positions and score the intervening odd positions."""
    train = slice(None, None, 2)
    check = slice(1, None, 2)
    errors = {}
    for degree in (1, 2, 3):
        coefficients = np.polyfit(x[train], y[train], degree)
        guesses = np.polyval(coefficients, x[check])
        errors[degree] = np.mean(np.abs(guesses - y[check]))
    return errors


class CurveTests(unittest.TestCase):
    def test_cubic(self):
        x = np.linspace(0, 5, 11)
        errors = compare(x, x ** 3)
        self.assertLess(errors[3], 1e-9)
        self.assertGreater(errors[2], 1)

    def test_straight_line(self):
        x = np.arange(11)
        self.assertAlmostEqual(compare(x, 2*x + 1)[1], 0)

    def test_hidden_values_do_not_change_fit(self):
        x = np.arange(11)
        y = x ** 3
        y[1::2] += 7
        self.assertAlmostEqual(compare(x, y)[3], 7)


if __name__ == "__main__":
    x = np.linspace(0, 5, 11)
    y = x ** 3
    print("Inputs", x)
    print("Outputs", y)
    for degree, error in compare(x, y).items():
        print(f"Degree {degree} | mean absolute error {error:.3f}")
