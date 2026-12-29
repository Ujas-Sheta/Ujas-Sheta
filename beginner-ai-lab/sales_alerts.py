"""Flag unusual sales using the interquartile range (IQR).

From beginner-ai-lab with Python 3.8 or newer run
    python3 sales_alerts.py
    python3 -m unittest -v sales_alerts

Learn typical variation from fictional daily can sales. Keep the new
days separate so that today's spike cannot move its own alert threshold.
The 1.5 multiplier is a rule of thumb. An alert invites investigation.

Practice
Change the multiplier to 2 in the demo. Predict which days will still
trigger alerts, then count them with a for loop and an if statement.
"""

from statistics import quantiles
import unittest

HISTORY = [8, 9, 10, 10, 11, 12, 12, 13, 14]
WEEK = [10, 6, 14, 15, 16, 5, 11]


def limits(history, multiplier=1.5):
    if len(history) < 4:
        raise ValueError("Provide at least four historical days.")
    if any(type(value) is not int or value < 0 for value in history):
        raise ValueError("Sales must be nonnegative whole numbers.")
    if type(multiplier) not in (int, float) or not 0 <= multiplier < float("inf"):
        raise ValueError("Choose a finite nonnegative multiplier.")
    lower, _, upper = quantiles(history, method="inclusive")
    margin = multiplier * (upper - lower)
    return max(0, lower - margin), upper + margin


def alerts(history, days, multiplier=1.5):
    low, high = limits(history, multiplier)
    result = []
    for day, sales in enumerate(days, start=1):
        if type(sales) is not int or sales < 0:
            raise ValueError("Sales must be nonnegative whole numbers.")
        if sales < low:
            result.append((day, sales, "low"))
        elif sales > high:
            result.append((day, sales, "high"))
    return result


class SalesTests(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(limits(HISTORY), (7, 15))

    def test_boundary_values_are_normal(self):
        self.assertEqual(alerts(HISTORY, [7, 15]), [])

    def test_preserves_day_numbers(self):
        self.assertEqual(alerts(HISTORY, WEEK),
                         [(2, 6, "low"), (5, 16, "high"), (6, 5, "low")])

    def test_constant_history(self):
        self.assertEqual(alerts([3] * 5, [3, 4]), [(2, 4, "high")])

    def test_no_future_leakage(self):
        self.assertEqual(alerts(HISTORY, [20, 5000])[0], (1, 20, "high"))

    def test_invalid_data(self):
        for history, days in [([1], []), ([-1] * 4, []), (HISTORY, [True])]:
            with self.assertRaises(ValueError):
                alerts(history, days)

    def test_invalid_multiplier(self):
        for value in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                limits(HISTORY, value)


if __name__ == "__main__":
    for day, cans, direction in alerts(HISTORY, WEEK, multiplier=1.5):
        print(f"Day {day} | {cans} cans | unusually {direction}")
