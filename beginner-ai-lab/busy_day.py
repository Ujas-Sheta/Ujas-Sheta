"""Learn a one-split decision tree from fictional paint sales.

From beginner-ai-lab with Python 3.8+ run
    python3 busy_day.py
    python3 -m unittest -v busy_day

Each pair contains the number of cans sold by noon and whether the shop
needed another cashier that afternoon. Try every possible cutoff where
a prediction could change. Keep the smallest cutoff on a tie.

Practice exercise
Change the label for 4 cans to True. Predict the new cutoff before running
the program again. Why must return come after the loop in count_correct?
"""

import unittest

TRAIN = [(2, False), (3, False), (4, False), (5, True), (6, True), (8, True)]
CHECK = [(4, False), (7, True), (3, False), (6, False), (5, True)]


def count_correct(days, cutoff):
    correct = 0
    for cans, needed_help in days:
        prediction = cans >= cutoff
        if prediction == needed_help:
            correct += 1
    return correct


def learn_cutoff(days):
    if not days:
        raise ValueError("Provide at least one labelled day.")
    for cans, label in days:
        if type(cans) is not int or cans < 0 or type(label) is not bool:
            raise ValueError("Use a nonnegative integer and a boolean per day.")

    # Include a cutoff above every observation so we can predict no help.
    candidates = {cans for cans, _ in days}
    candidates.add(max(candidates) + 1)
    best_score = -1
    for cutoff in sorted(candidates):
        score = count_correct(days, cutoff)
        if score > best_score:
            best_score = score
            best_cutoff = cutoff
    return best_cutoff


class BusyDayTests(unittest.TestCase):
    def test_inclusive_boundary(self):
        self.assertEqual(count_correct([(4, False), (5, True)], 5), 2)

    def test_learned_threshold(self):
        self.assertEqual(learn_cutoff([(1, False), (7, True)]), 7)

    def test_unseen_days(self):
        self.assertEqual(count_correct(CHECK, learn_cutoff(TRAIN)), 4)

    def test_tie_prefers_lower_threshold(self):
        self.assertEqual(learn_cutoff([(3, False), (3, True)]), 3)

    def test_no_busy_days(self):
        self.assertEqual(learn_cutoff([(3, False), (9, False)]), 10)

    def test_invalid_examples(self):
        for data in [[], [(-1, True)], [(3, "no")], [(True, False)]]:
            with self.assertRaises(ValueError):
                learn_cutoff(data)


if __name__ == "__main__":
    cutoff = learn_cutoff(TRAIN)
    print(f"Predict extra help at {cutoff} or more cans by noon.")
    print(f"Correct on unseen days = {count_correct(CHECK, cutoff)}/{len(CHECK)}")
    for cans, actual in CHECK:
        if (cans >= cutoff) != actual:
            print(f"Missed day with {cans} cans. Needed help = {actual}")
