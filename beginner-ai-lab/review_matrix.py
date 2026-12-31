"""Audit fictional predictions with a confusion matrix.

From beginner-ai-lab run
    python3 -m pip install pandas
    python3 review_matrix.py
    python3 -m unittest review_matrix

Practice
    Change the last prediction to delivery. Which cell moves?
    Compare the fraction routed automatically with the fraction
    of automatic decisions that were correct.
"""
import unittest
import pandas as pd

CASES = [
    ("billing", "billing"),
    ("billing", "delivery"),
    ("delivery", "delivery"),
    ("delivery", "review"),
]


def audit(cases):
    """Rows show actual queues. Columns show predicted queues."""
    if not cases:
        raise ValueError("Provide at least one labelled ticket")
    data = pd.DataFrame(cases, columns=["actual", "prediction"])
    if data.isna().any().any():
        raise ValueError("Missing labels would be dropped by crosstab")
    # The ticket router spells this outcome "manual review".
    data = data.replace("manual review", "review")
    table = pd.crosstab(data.actual, data.prediction)
    routed = data[data.prediction != "review"]
    coverage = len(routed) / len(data)
    accuracy = None if routed.empty else (routed.actual == routed.prediction).mean()
    return table, coverage, accuracy


class AuditTests(unittest.TestCase):
    def test_denominators(self):
        table, coverage, accuracy = audit(CASES)
        self.assertEqual(table.loc["billing", "delivery"], 1)
        self.assertEqual(coverage, 0.75)
        self.assertAlmostEqual(accuracy, 2/3)

    def test_all_reviewed(self):
        self.assertEqual(audit([("access", "review")])[1:], (0, None))

    def test_router_labels(self):
        cases = [("manual review", "review"), ("billing", "manual review"),
                 ("access", "access")]
        table, coverage, accuracy = audit(cases)
        self.assertEqual(table.loc["review", "review"], 1)
        self.assertEqual(table["review"].sum(), 2)
        self.assertAlmostEqual(coverage, 1/3)
        self.assertEqual(accuracy, 1)

    def test_incomplete_data(self):
        for cases in ([], [("billing", None)]):
            with self.assertRaises(ValueError):
                audit(cases)


if __name__ == "__main__":
    matrix, coverage, accuracy = audit(CASES)
    print(matrix)
    print(f"Automatically routed {coverage:.1%}")
    print("Accuracy unavailable" if accuracy is None else f"Routing accuracy {accuracy:.1%}")
