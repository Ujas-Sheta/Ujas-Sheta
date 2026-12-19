"""Match a colour to its nearest synthetic paint sample using 1-NN.

Run: python3 paint_matcher.py 38 84 145
See ties: python3 paint_matcher.py --all-ties 111 82 94
Test: python3 -m unittest -v paint_matcher

Each sample is a point with red, green and blue coordinates. The smallest
squared distance wins. Taking a square root would give the same ranking.
By default the first tied sample wins. RGB distance only approximates visual similarity.

Practice: Add a sample named Ocean at (38, 84, 145). Predict how the example
changes, then add a test for it. All colours are fictional.
"""

import argparse
import unittest


SAMPLES = {
    "Lake": (40, 85, 150),
    "Pine": (35, 110, 65),
    "Clay": (190, 80, 60),
    "Snow": (245, 245, 240),
}


def nearest_paints(rgb):
    """Return every equally close paint in sample order."""
    if len(rgb) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in rgb):
        raise ValueError("Enter three integers from 0 to 255.")

    def distance(name):
        sample = SAMPLES[name]
        return sum((a - b) ** 2 for a, b in zip(rgb, sample))

    scores = {name: distance(name) for name in SAMPLES}
    best = min(scores.values())
    return [name for name, score in scores.items() if score == best]


def nearest_paint(rgb):
    return nearest_paints(rgb)[0]


class PaintTests(unittest.TestCase):
    def test_exact_samples(self):
        for name, rgb in SAMPLES.items():
            self.assertEqual(nearest_paint(rgb), name)

    def test_nearby_colour(self):
        self.assertEqual(nearest_paint((36, 108, 70)), "Pine")

    def test_tie(self):
        self.assertEqual(nearest_paint((111, 82, 94)), "Pine")  # tied with Clay

    def test_all_ties(self):
        self.assertEqual(nearest_paints((111, 82, 94)), ["Pine", "Clay"])

    def test_one_step_breaks_tie(self):
        self.assertEqual(nearest_paints((110, 82, 94)), ["Pine"])
        self.assertEqual(nearest_paints((112, 82, 94)), ["Clay"])

    def test_invalid_values(self):
        for rgb in [(0, 1), (-1, 0, 0), (256, 0, 0), (1.5, 0, 0)]:
            with self.assertRaises(ValueError):
                nearest_paint(rgb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the closest fictional paint.")
    parser.add_argument("rgb", nargs=3, type=int)
    parser.add_argument("--all-ties", action="store_true",
                        help="Show all paints at the minimum RGB distance")
    args = parser.parse_args()
    try:
        matches = nearest_paints(args.rgb)
        print(", ".join(matches) if args.all_ties else matches[0])
    except ValueError as error:
        parser.error(str(error))

