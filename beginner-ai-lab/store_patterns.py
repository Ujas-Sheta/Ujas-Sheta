"""Classify fictional stores by sales pattern with NumPy and nearest centroids.

From beginner-ai-lab run
    python3 -m pip install numpy
    python3 store_patterns.py
    python3 store_patterns.py --explain
    python3 -m unittest -v store_patterns

    python3 store_patterns.py --evaluate

Practice: Move 25 sales from Tuesday to Thursday in the last check row.
Predict which pattern wins, then rerun --evaluate. Keep TRAIN fixed.

Each row is a store. Columns are Monday through Thursday in order.
Practice: Change the first row's Monday sales to 400. Predict the peak
days before running the script. Then multiply the row by 10. Does the
predicted pattern change? Try np.argmax on the row to see which tie wins.
"""
import argparse
import unittest
import numpy as np

DAYS = ("Mon", "Tue", "Wed", "Thu")
SALES = np.array([[200, 350, 150, 400],
                  [300, 100, 500, 250],
                  [450, 200, 350, 600],
                  [400, 350, 150, 400],
                  [60, 200, 200, 40]])
TRAIN = {
    "early": [[50, 30, 10, 10], [80, 80, 20, 20]],
    "middle": [[10, 40, 40, 10], [20, 60, 100, 20]],
    "late": [[10, 10, 30, 50], [20, 20, 80, 80]],
}


def shares(rows):
    """Convert each store's sales to proportions of its own total."""
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(DAYS) or not len(data):
        raise ValueError("Provide at least one row with four daily sales.")
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Sales must be finite and nonnegative.")
    totals = data.sum(axis=1, keepdims=True)
    if (totals <= 0).any() or not np.isfinite(totals).all():
        raise ValueError("Each store needs a positive finite total.")
    return data / totals


def details(rows):
    """Return peaks, nearest patterns and distances. Smaller is closer."""
    profiles = shares(rows)
    # Keep the column dimension so each row compares with its own maximum.
    peaks = profiles == profiles.max(axis=1, keepdims=True)
    centres = np.array([shares(group).mean(axis=0) for group in TRAIN.values()])
    results = []
    for profile, mask in zip(profiles, peaks):
        peak_days = [DAYS[i] for i in np.where(mask)[0]]
        distances = np.linalg.norm(centres - profile, axis=1)
        closest = np.isclose(distances, distances.min())
        labels = [name for name, match in zip(TRAIN, closest) if match]
        results.append((peak_days, labels, dict(zip(TRAIN, distances))))
    return results


def analyse(rows):
    return [(days, labels) for days, labels, _ in details(rows)]


# Fictional stores labelled separately, never used to calculate centres.
CHECKS = [
    ([42, 33, 15, 10], "early"),
    ([12, 38, 38, 12], "middle"),
    ([10, 15, 35, 40], "late"),
    ([15, 40, 35, 10], "middle"),
]


def evaluate(checks):
    """Count only unique correct predictions and show ties separately."""
    rows, expected = zip(*checks)
    correct = ties = 0
    for (_, labels), target in zip(analyse(rows), expected):
        if target not in TRAIN:
            raise ValueError(f"Unknown pattern {target}")
        if len(labels) > 1:
            ties += 1
        elif labels[0] == target:
            correct += 1
    return correct, ties


class PatternTests(unittest.TestCase):
    def test_held_out_examples(self):
        self.assertEqual(evaluate(CHECKS), (4, 0))

    def test_wrong_and_tied_predictions(self):
        cases = [([45, 35, 10, 10], "late"), ([55, 70, 55, 20], "early")]
        self.assertEqual(evaluate(cases), (0, 1))

    def test_unknown_label(self):
        with self.assertRaises(ValueError):
            evaluate([([1, 2, 3, 4], "unknown")])

    def test_exact_centre_distance(self):
        _, labels, distances = details([[45, 35, 10, 10]])[0]
        self.assertEqual(labels, ["early"])
        self.assertAlmostEqual(distances["early"], 0)

    def test_tied_patterns(self):
        _, labels, distances = details([[55, 70, 55, 20]])[0]
        self.assertEqual(labels, ["early", "middle"])
        self.assertAlmostEqual(distances["early"], distances["middle"])

    def test_peak_can_differ_from_pattern(self):
        days, labels, distances = details([[300, 100, 500, 250]])[0]
        self.assertEqual(days, ["Wed"])
        self.assertEqual(labels, ["late"])
        self.assertLess(distances["late"], distances["middle"])

    def test_peak_days(self):
        self.assertEqual([days for days, _ in analyse(SALES)],
                         [["Thu"], ["Wed"], ["Thu"], ["Mon", "Thu"], ["Tue", "Wed"]])

    def test_multiple_peaks(self):
        self.assertEqual(analyse([[400, 350, 150, 400]])[0][0], ["Mon", "Thu"])

    def test_centres(self):
        self.assertEqual(analyse([[45, 35, 10, 10]])[0][1], ["early"])
        self.assertEqual(analyse([[10, 35, 45, 10]])[0][1], ["middle"])
        self.assertEqual(analyse([[10, 10, 35, 45]])[0][1], ["late"])

    def test_scale_invariance(self):
        self.assertEqual(analyse(SALES), analyse(SALES * [[2], [10], [3], [4], [5]]))

    def test_each_row_sums_to_one(self):
        np.testing.assert_allclose(shares(SALES).sum(axis=1), 1)

    def test_bad_data(self):
        for rows in ([], [1, 2, 3, 4], [[1, 2]], [[0]*4],
                     [[-1, 2, 3, 4]], [[np.nan]*4], [[np.inf]*4]):
            with self.assertRaises(ValueError):
                analyse(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare fictional store patterns")
    parser.add_argument("--explain", action="store_true",
                        help="Show distances to each pattern. Smaller is closer.")
    parser.add_argument("--evaluate", action="store_true",
                        help="Check predictions against labelled synthetic stores.")
    args = parser.parse_args()
    if args.evaluate:
        correct, ties = evaluate(CHECKS)
        print(f"Held-out stores | correct {correct}/{len(CHECKS)} | ties {ties}")
    for store, (days, labels, distances) in enumerate(details(SALES), start=1):
        print(f"Store {store} | peak {', '.join(days)} | pattern {', '.join(labels)}")
        if args.explain:
            scores = [f"{name} {value:.4f}" for name, value in distances.items()]
            print("  Distance (smaller is closer) | " + " | ".join(scores))
