import unittest
from demo import SALES
from groups import classify, fit


class DemandTests(unittest.TestCase):
    def test_known_centres(self):
        self.assertEqual(fit(SALES), (5, 13))

    def test_frequency_matters(self):
        self.assertEqual(fit([1, 1, 4, 20]), (2, 20))

    def test_order_and_original_data(self):
        values = [12, 1, 3, 10]
        self.assertEqual(fit(values), fit(reversed(values)))
        self.assertEqual(values, [12, 1, 3, 10])

    def test_equal_error_uses_first_split(self):
        self.assertEqual(fit([0, 1, 2]), (0, 1.5))

    def test_midpoint(self):
        self.assertEqual(classify(9, (5, 13)), "lower")
        self.assertEqual(classify(10, (5, 13)), "higher")

    def test_bulk_order_changes_assignment(self):
        self.assertEqual(classify(12, fit(SALES)), "higher")
        self.assertEqual(classify(12, fit(SALES + [50])), "lower")

    def test_insufficient_variation(self):
        for values in ([], [5], [4, 4]):
            with self.assertRaises(ValueError):
                fit(values)

    def test_invalid_counts(self):
        for value in (-1, True, 1.5, "9"):
            with self.assertRaises(ValueError):
                fit([0, 2, value])
            with self.assertRaises(ValueError):
                classify(value, (5, 13))
