"""Which constant forecast survives a one-off bulk order?
From beginner-ai-lab with Python 3.10+ run
    python3 robust_baseline.py
    python3 -m unittest robust_baseline
Practice: Change 80 to 8. Compare the two errors again.
"""
from statistics import mean, median
import unittest


def compare(history, future):
    """Fit on past sales and measure mean absolute error on new days."""
    if not history or not future:
        raise ValueError("Both periods need sales")
    scores = {}
    for model in (mean, median):
        prediction = model(history)
        scores[model.__name__] = mean(abs(x - prediction) for x in future)
    return scores


class ForecastTests(unittest.TestCase):
    def test_spike(self):
        self.assertEqual(compare([5, 5, 50], [4, 6]), {"mean": 15, "median": 1})

    def test_mean_can_win(self):
        self.assertEqual(compare([0, 0, 9], [3]), {"mean": 0, "median": 3})

    def test_empty(self):
        with self.assertRaises(ValueError):
            compare([2], [])


if __name__ == "__main__":
    print(compare([6, 7, 7, 8, 80], [6, 7, 8]))
