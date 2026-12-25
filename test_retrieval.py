import unittest

from evaluate import evaluate_passages


PASSAGES = {
    "a": "The campus is open.",
    "b": "The library closes at six.",
    "c": "Returns close at six.",
}


def score(labels, ranked, k=2):
    cases = [{"query": "When does the library close?", "relevant_ids": labels}]
    return evaluate_passages(PASSAGES, cases, lambda q, n: [(PASSAGES[x], 0) for x in ranked], k)


class TestMetrics(unittest.TestCase):
    def test_overlap_with_the_is_not_a_hit(self):
        self.assertEqual(score(["b"], "a")["hit_rate_at_k"], 0)

    def test_second(self):
        result = score(["b", "c"], "ab")
        self.assertEqual(result["hit_rate_at_k"], 1)
        self.assertEqual(result["mean_recall_at_k"], 0.5)
        self.assertEqual(result["mrr_at_k"], 0.5)

    def test_duplicate(self):
        self.assertEqual(score(["b", "c"], "bb")["mean_recall_at_k"], 0.5)

    def test_cutoff(self):
        self.assertEqual(score(["b"], "ab", 1)["mrr_at_k"], 0)

    def test_missing(self):
        self.assertEqual(score(["b"], "")["mrr_at_k"], 0)

    def test_bad_labels(self):
        for labels in ([], ["z"], "abc"):
            with self.assertRaises(ValueError):
                score(labels, "b")

    def test_wrong_chunks(self):
        with self.assertRaises(ValueError):
            evaluate_passages(PASSAGES, [{"query": "q", "relevant_ids": ["a"]}],
                              lambda q, n: [("other", 0)])

    def test_macro(self):
        cases = [{"query": x, "relevant_ids": [x]} for x in ["a", "b"]]
        result = evaluate_passages(PASSAGES, cases, lambda q, n: [(PASSAGES["b"], 1)])
        self.assertEqual(result["mean_recall_at_k"], 0.5)
