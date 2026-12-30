"""Find a similar fictional paint order by litres and trip distance.

From beginner-ai-lab run
    python3 feature_scale.py
    python3 -m unittest feature_scale

Practice
    Convert kilometres to metres in both the examples and the query.
    Which result changes? Each scaled difference is divided by the
    training range, so the units cancel. Ignore constant features.
"""
from math import hypot
import unittest

# Name, litres, kilometres
ORDERS = [("A", 2, 20), ("B", 10, 12), ("C", 12, 112)]


def nearest(orders, query, scaled=True):
    """Use training ranges only. The first order wins a tie."""
    if not orders:
        raise ValueError("Provide at least one example")
    _, volumes, trips = zip(*orders)
    widths = [max(col) - min(col) for col in (volumes, trips)]
    litres, km = query

    def distance(order):
        _, volume, trip = order
        gaps = [volume - litres, trip - km]
        if scaled:
            gaps = [gap / width if width else 0
                    for gap, width in zip(gaps, widths)]
        return hypot(*gaps)

    return min(orders, key=distance)[0]


class ScaleTests(unittest.TestCase):
    def test_units(self):
        metres = [(name, v, k*1000) for name, v, k in ORDERS]
        self.assertEqual(nearest(ORDERS, (3, 14)), "A")
        self.assertEqual(nearest(metres, (3, 14000)), "A")

    def test_raw_distances(self):
        self.assertEqual(nearest(ORDERS, (3, 14), False), "A")
        self.assertEqual(nearest(ORDERS, (3, 12), False), "B")

    def test_constant_feature(self):
        self.assertEqual(nearest([("a", 1, 2), ("b", 1, 8)], (1, 7)), "b")

    def test_empty(self):
        with self.assertRaises(ValueError):
            nearest([], (1, 1))


if __name__ == "__main__":
    for factor, unit in [(1, "km"), (1000, "m")]:
        rows = [(name, v, k*factor) for name, v, k in ORDERS]
        query = (3, 14*factor)
        print(unit, "raw", nearest(rows, query, False), "scaled", nearest(rows, query))
