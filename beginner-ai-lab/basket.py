"""Learn product associations from eight fictional paint-shop baskets.

From beginner-ai-lab run with Python 3.8 or later
    python3 basket.py roller
    python3 -m unittest -v basket

Confidence measures how often a second item appears with the first.
Lift divides confidence by the second item's overall purchase rate.
A lift above one means the pair appears together more often than
independence predicts. Tiny samples can produce misleading patterns.

Practice exercise
Add two baskets containing only a roller. Predict how this changes
confidence for trays, then rerun the demo and check your prediction.
"""

import argparse
import unittest
from collections import Counter
from typing import NamedTuple


BASKETS = [
    ["roller", "tray", "paint"],
    ["roller", "tray"],
    ["roller", "tray", "paint"],
    ["roller", "paint"],
    ["brush", "paint"],
    ["brush", "tape", "paint"],
    ["brush", "tape", "paint"],
    ["tape", "paint"],
]


class Match(NamedTuple):
    item: str
    pairs: int
    confidence: float
    lift: float


def recommend(item, baskets=BASKETS, minimum_pairs=2):
    """Count each product once per basket, even if bought in bulk."""
    if type(minimum_pairs) is not int or minimum_pairs < 1:
        raise ValueError("minimum_pairs must be a positive integer")

    totals = Counter()
    together = Counter()
    for basket in baskets:
        products = set(basket)
        totals.update(products)
        if item in products:
            together.update(products - {item})

    matches = []
    for other, pairs in together.items():
        if pairs < minimum_pairs:
            continue
        confidence = pairs / totals[item]
        lift = confidence / (totals[other] / len(baskets))
        if lift > 1:
            matches.append(Match(other, pairs, confidence, lift))
    return sorted(matches, key=lambda m: (-m.lift, -m.pairs, m.item))


class BasketTests(unittest.TestCase):
    def test_tray_beats_common_paint(self):
        self.assertEqual(recommend("roller"), [Match("tray", 3, 0.75, 2.0)])

    def test_direction_changes_confidence(self):
        self.assertEqual(recommend("tray")[0], Match("roller", 3, 1.0, 2.0))

    def test_bulk_purchase_counts_once(self):
        rows = [["a", "b", "b"], ["a", "b"], ["c"]]
        self.assertEqual(recommend("a", rows), [Match("b", 2, 1.0, 1.5)])

    def test_unseen_or_empty(self):
        self.assertEqual(recommend("ladder"), [])
        self.assertEqual(recommend("roller", []), [])

    def test_rare_pairs_filtered(self):
        self.assertEqual(recommend("roller", minimum_pairs=4), [])

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            recommend("roller", minimum_pairs=0)

    def test_stable_ties(self):
        rows = [["a", "c", "b"], ["a", "c", "b"], ["d"]]
        self.assertEqual([m.item for m in recommend("a", rows)], ["b", "c"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find related paint supplies")
    parser.add_argument("item", type=str.lower)
    results = recommend(parser.parse_args().item)
    if not results:
        print("No supported pairing found.")
    for match in results:
        print(f"{match.item} | {match.pairs} pairs | "
              f"confidence {match.confidence:.0%} | lift {match.lift:.2f}")
