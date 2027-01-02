"""Learn the next word from fictional paint counter requests.
From beginner-ai-lab with Python 3.10+ run
    python3 next_word.py
    python3 -m unittest next_word
Practice: Add two requests ending in 'blue tape'. Predict the new winner.
"""
from collections import Counter, defaultdict
import unittest


def train(requests):
    """Count neighbours inside each request, keeping requests separate."""
    counts = defaultdict(Counter)
    for request in requests:
        words = request.casefold().split()
        for word, following in zip(words, words[1:]):
            counts[word][following] += 1
    return dict(counts)


def suggest(model, word):
    """Return the most frequent continuation and its observed share."""
    options = model.get(word.strip().casefold())
    if not options:
        return None
    best = min(options, key=lambda w: (-options[w], w))
    return best, options[best] / sum(options.values())


class SuggestTests(unittest.TestCase):
    def test_frequency(self):
        model = train(["blue paint", "BLUE tape", "blue paint"])
        self.assertEqual(suggest(model, "Blue"), ("paint", 2 / 3))

    def test_boundaries(self):
        model = train(["red", "blue paint"])
        for word in ("red", "paint", "unknown"):
            self.assertIsNone(suggest(model, word))

    def test_alphabetical_tie(self):
        self.assertEqual(suggest(train(["get tape", "get paint"]), "get"),
                         ("paint", 0.5))


if __name__ == "__main__":
    model = train(["need blue paint", "buy blue tape", "blue paint please"])
    print("After blue, suggested word and observed share", suggest(model, "blue"))
