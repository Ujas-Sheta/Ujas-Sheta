"""Estimate missing paint sales with pandas using only past observations.

Run from beginner-ai-lab
    python3 -m pip install pandas
    python3 missing_sales.py
    python3 -m unittest -v missing_sales

Practice
    Change the historical primer sale of 90 to 900. Predict how the mean
    and median will change. Run the demo again and compare the errors.
"""
import unittest

import pandas as pd


# Synthetic daily units sold. Zero is a real observation.
HISTORY = pd.DataFrame({
    "product": ["primer"] * 3 + ["gloss"] * 3,
    "units": [8, 10, 90, 0, 2, 4],
})


def estimate(history, today):
    """Use each product's historical median, then the overall median."""
    fallback = history["units"].median()
    if pd.isna(fallback):
        raise ValueError("Need at least one known historical sale")
    medians = history.groupby("product")["units"].median()
    guesses = today["product"].map(medians).fillna(fallback)
    return today["units"].astype(float).fillna(guesses)


def demo():
    # Hide known answers so we can measure errors on the same examples.
    checks = pd.DataFrame({"product": ["primer", "gloss", "matte"],
                           "units": [11, 3, 5]})
    hidden = checks.assign(units=float("nan"))
    predictions = pd.DataFrame({
        "zero": hidden["units"].fillna(0),
        "overall mean": hidden["units"].fillna(HISTORY["units"].mean()),
        "product median": estimate(HISTORY, hidden),
    })
    errors = predictions.sub(checks["units"], axis=0).abs()
    print(checks.join(predictions).to_string(index=False))
    print("Mean absolute error in units")
    print(errors.mean().round(2).to_string())


class EstimateTests(unittest.TestCase):
    def test_missing_and_real_zero(self):
        today = pd.DataFrame({"product": ["primer", "gloss", "primer"],
                              "units": [None, None, 0]}, index=[4, 9, 1])
        result = estimate(HISTORY, today)
        self.assertEqual(result.tolist(), [10, 2, 0])
        self.assertEqual(result.index.tolist(), [4, 9, 1])
        self.assertEqual(today["units"].isna().sum(), 2)

    def test_unknown_product_uses_training_data_only(self):
        today = pd.DataFrame({"product": ["new", "new"], "units": [None, 999]})
        self.assertEqual(estimate(HISTORY, today).tolist(), [6, 999])

    def test_no_history(self):
        with self.assertRaises(ValueError):
            estimate(HISTORY.iloc[:0], HISTORY)


if __name__ == "__main__":
    demo()
