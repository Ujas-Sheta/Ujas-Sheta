"""Compare forecasts on the same dates using Python 3.8+.

Run from beginner-ai-lab/sales_forecast
    python3 forecast.py
    python3 backtest.py
    python3 -m unittest -v

Practice
Replace SALES with a steadily rising list from 1 to 14. Guess which
method will have less error before running the comparison again.
Reverse that list. Which metric changes sign and why?
"""
from statistics import mean
from forecast import SALES, predict


def backtest(sales, window=3):
    """Each row holds day number, yesterday, moving average and actual."""
    if type(window) is not int or not 1 <= window < len(sales):
        raise ValueError("Leave at least one day for testing.")
    if any(type(x) is not int or x < 0 for x in sales):
        raise ValueError("Use nonnegative whole can counts.")
    rows = []
    for index in range(window, len(sales)):
        # The slice stops before the day we want to predict.
        past = sales[index - window:index]
        rows.append((index + 1, past[-1], predict(past, window), sales[index]))
    return rows


def errors(rows):
    """Mean absolute error in cans for each method."""
    last = mean(abs(yesterday - actual) for _, yesterday, _, actual in rows)
    moving = mean(abs(estimate - actual) for _, _, estimate, actual in rows)
    return last, moving


def bias(rows):
    """Mean forecast minus actual. Positive means overestimating on average."""
    last = mean(yesterday - actual for _, yesterday, _, actual in rows)
    moving = mean(estimate - actual for _, _, estimate, actual in rows)
    return last, moving


if __name__ == "__main__":
    results = backtest(SALES)
    print("Day  Yesterday  Average  Actual")
    for day, previous, average, actual in results:
        print(f"{day:3} {previous:10} {average:8.2f} {actual:7}")
    last, moving = errors(results)
    print(f"Mean absolute errors in cans | yesterday {last:.2f} | average {moving:.2f}")
    last_bias, moving_bias = bias(results)
    print("Bias in cans (+ high, - low) | "
          f"yesterday {last_bias:+.2f} | average {moving_bias:+.2f}")
