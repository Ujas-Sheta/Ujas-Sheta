"""Paint sales lab | Python 3.8+ | Run from beginner-ai-lab/paint_sales

python3 sales.py 30
python3 evaluate.py
python3 -m unittest -v

With 30 visitors the line predicts 16 cans. Each additional visitor adds
0.54 cans on average in this fictional example. Keep fractional estimates
when measuring error so rounding does not hide a miss.

Practice: Copy TRAIN into a new list, change the last day's sales from
27 to 15 and fit again. Predict whether the slope will rise or fall first.
Compare errors on the same HOLDOUT days. Avoid training on those days.
"""
from statistics import mean
from sales import TRAIN, fit, predict

# Keep these fictional days separate until after training.
HOLDOUT = [(15, 9), (25, 12), (35, 19), (45, 23)]


def mae(model, days):
    """Average size of the error in cans, ignoring its direction."""
    return mean(abs(predict(model, x) - y) for x, y in days)


if __name__ == "__main__":
    baseline = (0, mean(y for _, y in TRAIN))
    for name, model in [("Average", baseline), ("Regression", fit(TRAIN))]:
        print(f"{name} error: {mae(model, HOLDOUT):.2f} cans")
