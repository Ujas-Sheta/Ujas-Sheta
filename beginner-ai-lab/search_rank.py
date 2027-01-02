"""How often does a search engine put a useful answer near the top?
From beginner-ai-lab with Python 3.10+ run
    python3 search_rank.py
    python3 -m unittest search_rank
Practice: Move the first useful result from rank 2 to rank 4.
How does this affect mean reciprocal rank (MRR)?
"""
from statistics import mean
import unittest


def mrr(queries):
    """Each list marks useful results with 1, in display order."""
    scores = []
    for results in queries:
        if any(x not in (0, 1) for x in results):
            raise ValueError("Use binary relevance labels")
        first = next((i for i, hit in enumerate(results, 1) if hit), None)
        scores.append(1 / first if first else 0)
    if not scores:
        raise ValueError("Provide at least one query")
    return mean(scores)


class RankingTests(unittest.TestCase):
    def test_first_only(self):
        self.assertEqual(mrr([[0, 1, 1]]), 0.5)

    def test_misses_count(self):
        self.assertEqual(mrr([[1], [], [0], [1]]), 0.5)

    def test_invalid(self):
        for queries in ([], [[1, 2]]):
            with self.assertRaises(ValueError):
                mrr(queries)


if __name__ == "__main__":
    before = [[0, 1, 0, 0], [0, 0, 1], []]
    after = [[1, 0, 0, 0], [0, 1, 0], []]
    print(f"Same three queries, MRR before {mrr(before):.3f}, after {mrr(after):.3f}")
