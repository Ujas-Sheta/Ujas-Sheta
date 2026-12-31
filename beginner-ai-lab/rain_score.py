"""How much does a confident mistake cost? Use fictional rainy days.

From beginner-ai-lab run
    python3 rain_score.py
    python3 -m unittest rain_score

Practice
    Change the last observation to 1. Predict which forecast benefits
    more. Smaller mean squared probability errors are better.
"""
import unittest
from statistics import mean

RAIN = [1, 0, 1, 0]
FORECASTS = {
    "cautious": [0.7, 0.3, 0.7, 0.7],
    "confident": [0.99, 0.01, 0.99, 0.99],
}


def brier(probabilities, observations):
    if not observations or len(probabilities) != len(observations):
        raise ValueError("Provide one forecast for each observed day")
    if any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Probabilities must be between zero and one")
    if any(y not in (0, 1) for y in observations):
        raise ValueError("Use 1 for rain and 0 for dry")
    return mean((p - y) ** 2 for p, y in zip(probabilities, observations))


class ScoreTests(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(brier(RAIN, RAIN), 0)

    def test_equal_accuracy_different_scores(self):
        for values in FORECASTS.values():
            self.assertEqual([int(p >= 0.5) for p in values], [1, 0, 1, 1])
        self.assertAlmostEqual(brier(FORECASTS["cautious"], RAIN), 0.19)
        self.assertAlmostEqual(brier(FORECASTS["confident"], RAIN), 0.2451)

    def test_bad_inputs(self):
        for p, y in [([], []), ([1], RAIN), ([1.1], [0]), ([0], [2])]:
            with self.assertRaises(ValueError):
                brier(p, y)


if __name__ == "__main__":
    for name, values in FORECASTS.items():
        print(f"{name} | Brier score {brier(values, RAIN):.4f}")
