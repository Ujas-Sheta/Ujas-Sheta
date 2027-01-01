"""Spot spikes in a fictional temperature sensor.
From beginner-ai-lab with Python 3.10+ run
    python3 sensor_zscore.py
    python3 -m unittest sensor_zscore
Practice: Include the spike in training. How does its score change?
"""
from statistics import mean, pstdev
import unittest


def zscore(history, reading):
    """Treat the reference window as the full baseline population."""
    if not history:
        raise ValueError("Provide a reference window")
    spread = pstdev(history)
    if spread == 0:
        raise ValueError("A constant baseline has no usable spread")
    return (reading - mean(history)) / spread


class SensorTests(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(zscore([18, 22], 14), -3)
        self.assertEqual(zscore([18, 22], 26), 3)

    def test_convert_units(self):
        self.assertAlmostEqual(zscore([18, 22], 21), zscore([64.4, 71.6], 69.8))

    def test_no_spread(self):
        for history in ([], [5, 5]):
            with self.assertRaises(ValueError):
                zscore(history, 6)


if __name__ == "__main__":
    for value in [20, 21, 32]:
        score = zscore([19, 20, 21, 20], value)
        print(value, round(score, 2), "inspect" if abs(score) >= 3 else "typical")
