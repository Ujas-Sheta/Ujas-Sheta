"""Can a model that memorizes stores predict sales for a new store?

From beginner-ai-lab run
    python3 -m pip install pandas
    python3 group_split.py
    python3 -m unittest group_split

Practice
    Hold out store B instead of C. Compare the error with the original.
    Decide which split fits a new branch and which fits returning stores.
"""
import unittest
import pandas as pd

SALES = pd.DataFrame({
    "store": ["A", "B", "C", "A", "B", "C"],
    "day": [1, 1, 1, 2, 2, 2],
    "units": [5, 15, 40, 6, 14, 41],
})


def evaluate(data, held_out):
    train = data.loc[~held_out]
    test = data.loc[held_out]
    if train.empty or test.empty:
        raise ValueError("Both splits need examples")
    averages = train.groupby("store").units.mean()
    guesses = test.store.map(averages).fillna(train.units.mean())
    overlap = set(train.store) & set(test.store)
    return sorted(overlap), (test.units - guesses).abs().mean()


class SplitTests(unittest.TestCase):
    def test_returning_stores(self):
        self.assertEqual(evaluate(SALES, SALES.day == 2), (["A", "B", "C"], 1))

    def test_new_store_fallback(self):
        self.assertEqual(evaluate(SALES, SALES.store == "C"), ([], 30.5))

    def test_empty_split(self):
        with self.assertRaises(ValueError):
            evaluate(SALES, SALES.day == 3)


if __name__ == "__main__":
    for name, mask in [("Next day", SALES.day == 2), ("New store", SALES.store == "C")]:
        shared, error = evaluate(SALES, mask)
        print(f"{name} | shared stores {shared} | mean absolute error {error:.2f}")
