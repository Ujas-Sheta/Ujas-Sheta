"""Find the best two groups for a small list of daily sales."""
from statistics import mean


def fit(sales):
    """Try every split between distinct counts and minimize squared error."""
    counts = list(sales)
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Use nonnegative whole numbers of cans.")
    if len(set(counts)) < 2:
        raise ValueError("Two groups require at least two distinct sales counts.")

    counts.sort()
    best_error = None
    for i in range(1, len(counts)):
        if counts[i - 1] == counts[i]:
            continue
        lower, upper = counts[:i], counts[i:]
        a, b = mean(lower), mean(upper)
        error = sum((n - a) ** 2 for n in lower)
        error += sum((n - b) ** 2 for n in upper)
        # Keep the earliest split if two scores tie.
        if best_error is None or error < best_error:
            best_error = error
            centres = (a, b)
    return centres


def classify(cans, centres):
    """Assign a day to its nearest centre. Midpoint ties go lower."""
    if type(cans) is not int or cans < 0:
        raise ValueError("Enter a nonnegative whole number of cans.")
    low, high = centres
    if abs(cans - low) <= abs(cans - high):
        return "lower"
    return "higher"
