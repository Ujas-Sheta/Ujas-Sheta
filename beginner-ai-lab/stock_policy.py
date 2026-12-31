"""Choose how many fictional paint cans to stock for one day.

From beginner-ai-lab run
    python3 stock_policy.py
    python3 -m unittest stock_policy

Each leftover can costs one point. Each missed sale costs more when
the shortage penalty rises. All leftover stock expires in this toy model.

Practice
    Try a shortage penalty of 5. Predict the order quantity before
    running the demo. Compare policies on the same unseen days.
"""
import unittest

HISTORY = [2, 3, 4, 7, 9]
UNSEEN = [3, 6, 8]


def loss(quantity, demand, penalty):
    if demand > quantity:
        return (demand - quantity) * penalty
    return quantity - demand


def learn(history, penalty):
    if not history or any(type(x) is not int or x < 0 for x in history):
        raise ValueError("Use nonnegative whole can counts")
    if type(penalty) is not int or penalty < 1:
        raise ValueError("Use a positive whole penalty")
    # The cost is linear between observed demands. Try each endpoint.
    return min(sorted(set(history)),
               key=lambda q: sum(loss(q, x, penalty) for x in history))


class PolicyTests(unittest.TestCase):
    def test_shift(self):
        self.assertEqual(learn(HISTORY, 1), 4)
        self.assertEqual(learn(HISTORY, 3), 7)

    def test_repeat_counts_and_ties(self):
        self.assertEqual(learn([9, 2], 1), 2)
        self.assertEqual(learn([9, 2, 9], 1), 9)

    def test_invalid(self):
        for data, penalty in [([], 1), ([-1], 1), ([2], 0)]:
            with self.assertRaises(ValueError):
                learn(data, penalty)


if __name__ == "__main__":
    for penalty in (1, 3):
        q = learn(HISTORY, penalty)
        cost = sum(loss(q, x, penalty) for x in UNSEEN)
        print(f"Penalty {penalty} | stock {q} | unseen cost {cost}")
