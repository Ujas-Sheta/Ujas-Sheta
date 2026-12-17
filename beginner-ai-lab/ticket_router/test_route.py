import unittest
from route import EXAMPLES, REVIEW, explain, route, similarity, words
from evaluate import CASES


class RouterTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(words("CODE, code!"), {"code": 2})

    def test_scale_invariance(self):
        self.assertAlmostEqual(similarity(words("a b"), words("a b a b")), 1)

    def test_empty_input(self):
        self.assertEqual(route("..."), REVIEW)

    def test_unseen_vocabulary(self):
        self.assertEqual(route("store hours"), REVIEW)

    def test_equal_matches_across_queues(self):
        self.assertEqual(route("order"), REVIEW)

    def test_weak_overlap(self):
        self.assertEqual(route("can someone check the order details please"), REVIEW)

    def test_clear_routes(self):
        for queue, text in [("billing", "CHARGED twice!"),
                            ("delivery", "damaged parcel"),
                            ("access", "reset password")]:
            with self.subTest(text=text):
                self.assertEqual(route(text), queue)

    def test_separate_examples(self):
        training = [words(s) for samples in EXAMPLES.values() for s in samples]
        for text, _ in CASES:
            self.assertNotIn(words(text), training)


class ExplanationTests(unittest.TestCase):
    """Try python3 route.py --explain "order" and then add "tracking".

    Predict which queue will win before running the second example.
    """

    def test_tie_explains_both_queues(self):
        queue, reason, scores = explain("order")
        self.assertEqual(queue, REVIEW)
        self.assertEqual(reason, "tie between billing and delivery")
        self.assertAlmostEqual(scores["billing"], scores["delivery"])

    def test_no_overlap_differs_from_weak_overlap(self):
        self.assertEqual(explain("hours")[1], "no shared words")
        self.assertEqual(explain("please check my invoice for me")[1], "weak match")

    def test_clear_winner(self):
        queue, reason, scores = explain("tracking order")
        self.assertEqual((queue, reason), ("delivery", "unique match"))
        self.assertGreater(scores["delivery"], scores["billing"])

    def test_explanation_matches_standard_output(self):
        for text, _ in CASES:
            self.assertEqual(explain(text)[0], route(text))
