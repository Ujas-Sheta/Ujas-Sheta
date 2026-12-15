"""Fit a straight line to fictional paint sales. No external packages needed."""
from statistics import mean

# Each pair is (customers visiting the store, cans sold).
TRAIN = [(10, 6), (20, 9), (30, 17), (40, 21), (50, 27)]


def fit(rows):
    """Return slope and intercept of the least-squares line."""
    if len(rows) < 2:
        raise ValueError("Provide at least two observations.")
    xs, ys = zip(*rows)
    x_bar, y_bar = mean(xs), mean(ys)
    spread = sum((x - x_bar) ** 2 for x in xs)
    if spread == 0:
        raise ValueError("Visitor counts must vary.")
    slope = sum((x - x_bar) * (y - y_bar) for x, y in rows) / spread
    return slope, y_bar - slope * x_bar


def predict(model, visitors):
    if visitors < 0:
        raise ValueError("Visitor count cannot be negative.")
    slope, intercept = model
    return max(0.0, slope * visitors + intercept)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Estimate paint sales from visitors.")
    parser.add_argument("visitors", type=int)
    args = parser.parse_args()
    try:
        print(f"Estimated cans: {predict(fit(TRAIN), args.visitors):.1f}")
    except ValueError as error:
        parser.error(str(error))
    if not 10 <= args.visitors <= 50:
        print("Outside the training range. This estimate may be unreliable.")
