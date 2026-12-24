import unittest
from forecast import predict
from backtest import backtest, bias, errors


class ForecastTests(unittest.TestCase):
    def test_only_recent_days_count(self):
        self.assertEqual(predict([100, 2, 4, 6]), 4)

    def test_fractional_forecast(self):
        self.assertEqual(predict([0, 1], 2), 0.5)

    def test_single_day_baseline(self):
        self.assertEqual(backtest([3, 7], 1), [(2, 3, 3, 7)])

    def test_forecast_precedes_observation(self):
        original = backtest([2, 4, 6, 8], 2)
        changed = backtest([2, 4, 100, 0], 2)
        self.assertEqual(original[0][:3], changed[0][:3])
        self.assertEqual(changed[1], (4, 100, 52, 0))

    def test_same_dates_and_absolute_errors(self):
        rows = backtest([2, 4, 2, 4], 2)
        self.assertEqual([row[0] for row in rows], [3, 4])
        self.assertEqual(errors(rows), (2, 1))

    def test_bad_windows(self):
        for size in [0, -1, True, 1.5, 4]:
            with self.assertRaises(ValueError):
                predict([1, 2], size)

    def test_no_test_day(self):
        with self.assertRaises(ValueError):
            backtest([2, 3, 4])

    def test_invalid_final_observation(self):
        for value in [-1, True, 2.4]:
            with self.assertRaises(ValueError):
                backtest([1, 2, 3, value])


class BiasTests(unittest.TestCase):
    def test_rising_sales(self):
        self.assertEqual(bias(backtest(list(range(1, 15)))), (-1, -2))

    def test_falling_sales(self):
        self.assertEqual(bias(backtest(list(range(14, 0, -1)))), (1, 2))

    def test_opposite_errors_cancel_only_in_bias(self):
        rows = backtest([2, 4, 2, 4], 2)
        self.assertEqual(bias(rows), (0, 0))
        self.assertEqual(errors(rows), (2, 1))
