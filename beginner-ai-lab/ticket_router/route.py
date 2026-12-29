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


MIN_SCORE = 0.4


def explain(text):
    """Return the suggested queue, decision reason and per-queue similarities."""
    query = words(text)
    scores = {}
    for queue, samples in EXAMPLES.items():
        scores[queue] = max(similarity(query, words(s)) for s in samples)
    best = max(scores.values())
    winners = [q for q, score in scores.items() if isclose(score, best)]
    if best == 0:
        return REVIEW, "no shared words", scores
    if best < MIN_SCORE:
        return REVIEW, "weak match", scores
    if len(winners) != 1:
        return REVIEW, "tie between " + " and ".join(sorted(winners)), scores
    return winners[0], "unique match", scores


def route(text):
    return explain(text)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket")
    parser.add_argument("--explain", action="store_true",
                        help="Show why a queue or manual review was selected")
    args = parser.parse_args()
    queue, reason, scores = explain(args.ticket)
    print(queue)
    if args.explain:
        print(reason)
        print(f"Minimum similarity = {MIN_SCORE:.2f}")
        for label, score in sorted(scores.items()):
            print(f"{label} = {score:.3f}")
