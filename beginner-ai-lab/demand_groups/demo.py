"""Run from beginner-ai-lab/demand_groups with Python 3.8 or newer.

python3 demo.py
python3 -m unittest -v

The shop counts below are fictional. The algorithm receives no labels.
We choose two groups in advance, then learn their centres from the counts.

Practice
Before running the second example, guess what happens to a 12-can day
when a single 50-can order enters the history. Try 20 instead of 50.
Why can one large number affect many ordinary days?
"""
from groups import classify, fit

SALES = [4, 12, 5, 14, 6, 13, 5, 13]


def describe(history):
    centres = fit(history)
    print(f"Group centres in cans = {centres}")
    for group in ("lower", "higher"):
        members = [n for n in history if classify(n, centres) == group]
        print(f"{group} sales = {sorted(members)}")
    print(f"A 12-can day belongs to the {classify(12, centres)} group.")


if __name__ == "__main__":
    print("Original history")
    describe(SALES)
    print("After a bulk order")
    describe(SALES + [50])
