"""Learn a two-colour palette from a synthetic strip using NumPy.

From beginner-ai-lab run
    python3 -m pip install numpy
    python3 palette_reduce.py
    python3 -m unittest palette_reduce

Practice
    Replace the final red sample with green. Predict which group it joins.
    The first and last samples seed the centres, so try reordering too.
"""
import unittest
import numpy as np

STRIP = [[0, 0, 200], [0, 0, 220], [200, 0, 0], [240, 0, 0]]


def reduce_strip(samples):
    pixels = np.asarray(samples, dtype=float)
    if pixels.ndim != 2 or pixels.shape[1] != 3 or len(pixels) < 2:
        raise ValueError("Provide at least two RGB triples")
    if not np.all((pixels >= 0) & (pixels <= 255)):
        raise ValueError("Channels must be in the range 0 to 255")
    centres = pixels[[0, -1]]
    if np.array_equal(*centres):
        raise ValueError("Choose distinct first and last colours")
    for _ in range(100):
        distances = np.linalg.norm(pixels[:, None, :] - centres, axis=2)
        labels = distances.argmin(axis=1)
        updated = np.array([pixels[labels == i].mean(axis=0) for i in range(2)])
        if np.array_equal(updated, centres):
            return centres, labels
        centres = updated
    raise RuntimeError("Palette did not settle")


class PaletteTests(unittest.TestCase):
    def test_groups(self):
        centres, labels = reduce_strip(STRIP)
        np.testing.assert_array_equal(labels, [0, 0, 1, 1])
        np.testing.assert_allclose(centres, [[0, 0, 210], [220, 0, 0]])

    def test_midpoint_prefers_first(self):
        _, labels = reduce_strip([[0]*3, [10]*3, [20]*3])
        self.assertEqual(labels.tolist(), [0, 0, 1])

    def test_invalid(self):
        for rows in [[], [[0]*3]*2, [[0]*3, [256]*3]]:
            with self.assertRaises(ValueError):
                reduce_strip(rows)


if __name__ == "__main__":
    palette, indices = reduce_strip(STRIP)
    print("Palette", palette)
    print("Reconstructed strip", palette[indices])
