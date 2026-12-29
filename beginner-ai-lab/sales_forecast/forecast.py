"""Forecast the next day's paint sales from fictional daily can counts."""
from statistics import mean

SALES = [9, 11, 10, 12, 8, 11, 10, 13, 9, 12, 11, 10, 14, 12]


def predict(history, window=3):
    """A window of one repeats yesterday's sales."""
    if type(window) is not int or window < 1:
        raise ValueError("Choose a positive whole number of days.")
    if len(history) < window:
        raise ValueError("Provide enough history for the chosen window.")
    recent = history[-window:]
    for count in recent:
        if type(count) is not int or count < 0:
            raise ValueError("Use nonnegative whole can counts.")
    return mean(recent)


if __name__ == "__main__":
    print(f"Next day estimate = {predict(SALES):.2f} cans")
