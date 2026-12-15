import unittest

from sales import fit, predict, TRAIN
from evaluate import HOLDOUT, mae


class TestSales(unittest.TestCase):
    def test_known_line(self):
        model = fit([(0, 1), (2, 5), (4, 9)])
        self.assertEqual(predict(model, 3), 7)

    def test_bad_training_data(self):
        for rows in [[], [(5, 3)], [(5, 2), (5, 4)]]:
            with self.assertRaises(ValueError):
                fit(rows)

    def test_negative_visitors(self):
        with self.assertRaises(ValueError):
            predict((1, 0), -1)

    def test_nonnegative_prediction(self):
        self.assertEqual(predict((1, -2), 0), 0)

    def test_errors_do_not_cancel(self):
        self.assertEqual(mae((0, 5), [(1, 3), (2, 7)]), 2)

    def test_holdout(self):
        self.assertTrue(set(TRAIN).isdisjoint(HOLDOUT))
        self.assertAlmostEqual(mae(fit(TRAIN), HOLDOUT), (1.1 + 1.3 + 0.3 + 1.1) / 4)
