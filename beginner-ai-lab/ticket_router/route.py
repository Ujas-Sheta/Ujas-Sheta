"""Suggest a support queue from fictional examples using cosine similarity."""
import argparse
import re
from collections import Counter
from math import sqrt, isclose

EXAMPLES = {
    "billing": ["invoice total looks wrong", "charged twice for order"],
    "delivery": ["parcel arrived damaged", "tracking shows missing order"],
    "access": ["login code expired", "password reset failed"],
}
REVIEW = "manual review"


def words(text):
    return Counter(re.findall(r"[a-z]+", text.lower()))


def similarity(left, right):
    # Compare word counts, adjusting for message length.
    dot = sum(count * right[word] for word, count in left.items())
    size = sqrt(sum(n*n for n in left.values()) * sum(n*n for n in right.values()))
    return dot / size if size else 0.0


def route(text):
    query = words(text)
    scores = {}
    for queue, samples in EXAMPLES.items():
        scores[queue] = max(similarity(query, words(s)) for s in samples)
    best = max(scores.values())
    winners = [q for q, score in scores.items() if isclose(score, best)]
    if best < 0.4 or len(winners) != 1:
        return REVIEW
    return winners[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket")
    print(route(parser.parse_args().ticket))
