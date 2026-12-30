"""Measure the cost of missed staffing requests in the busy-day lab.

From beginner-ai-lab run
    python3 staffing_cost.py
    python3 -m unittest staffing_cost

Practice
    Change the missed request cost from 4 to 1. Predict whether the
    chosen cutoff changes. Keep the fictional CHECK days for scoring.
"""
import unittest
from busy_day import CHECK, staffing_errors

# A noisy training set where one cutoff cannot satisfy every label.
DAYS = [(2, False), (4, True), (5, False), (6, False), (7, True)]


def cost(days, cutoff, missed_cost):
    extra, missed = staffing_errors(days, cutoff)
    return extra + missed * missed_cost


def choose(days, missed_cost):
    """Minimize training cost, preferring the lower cutoff on a tie."""
    if not days or type(missed_cost) is not int or missed_cost < 1:
        raise ValueError("Provide days and a positive whole missed request cost")
    options = {count for count, _ in days}
    options.add(max(options) + 1)
    return min(options, key=lambda k: (cost(days, k, missed_cost), k))


class CostTests(unittest.TestCase):
    def test_cost_changes_decision(self):
        self.assertEqual(choose(DAYS, 1), 7)
        self.assertEqual(choose(DAYS, 4), 4)

    def test_tie(self):
        self.assertEqual(choose(DAYS, 2), 4)

    def test_no_requests(self):
        self.assertEqual(choose([(5, False)], 3), 6)

    def test_invalid_cost(self):
        with self.assertRaises(ValueError):
            choose(DAYS, 0)


if __name__ == "__main__":
    for weight in (1, 4):
        cutoff = choose(DAYS, weight)
        print(f"Miss cost {weight} | cutoff {cutoff} | "
              f"held-out cost {cost(CHECK, cutoff, weight)}")
