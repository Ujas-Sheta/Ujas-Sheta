"""Match a colour to its nearest synthetic paint sample using 1-NN.

Run: python3 paint_matcher.py 38 84 145
Test: python3 -m unittest -v paint_matcher

Each sample is a point with red, green and blue coordinates. The smallest
squared distance wins. Taking a square root would give the same ranking.
Ties go to the first sample. RGB distance only approximates visual similarity.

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


def nearest_paint(rgb):
    if len(rgb) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in rgb):
        raise ValueError("Enter three integers from 0 to 255.")

    def distance(name):
        sample = SAMPLES[name]
        return sum((a - b) ** 2 for a, b in zip(rgb, sample))

    return min(SAMPLES, key=distance)


class PaintTests(unittest.TestCase):
    def test_exact_samples(self):
        for name, rgb in SAMPLES.items():
            self.assertEqual(nearest_paint(rgb), name)

    def test_nearby_colour(self):
        self.assertEqual(nearest_paint((36, 108, 70)), "Pine")

    def test_tie(self):
        self.assertEqual(nearest_paint((111, 82, 94)), "Pine")  # tied with Clay

    def test_invalid_values(self):
        for rgb in [(0, 1), (-1, 0, 0), (256, 0, 0), (1.5, 0, 0)]:
            with self.assertRaises(ValueError):
                nearest_paint(rgb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the closest fictional paint.")
    parser.add_argument("rgb", nargs=3, type=int)
    args = parser.parse_args()
    try:
        print(nearest_paint(args.rgb))
    except ValueError as error:
        parser.error(str(error))

