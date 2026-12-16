import unittest
from route import EXAMPLES, REVIEW, route, similarity, words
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
