"""Evaluate ranked passages independently of generated answer wording."""
from statistics import mean


def evaluate_passages(corpus, questions, retrieve, k=2):
    """Score (text, score) pairs against independently labeled passage IDs.

    corpus maps unique IDs to exact indexed chunks. Each question must have
    a query and nonempty relevant_ids. A gold answer alone cannot establish
    passage relevance.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    ids = {text: key for key, text in corpus.items()}
    if not ids or len(ids) != len(corpus):
        raise ValueError("Use a nonempty corpus of distinct passage texts")

    rows = []
    for case in questions:
        labels = case.get("relevant_ids")
        if not isinstance(labels, (set, list, tuple)) or not labels:
            raise ValueError("Each question needs at least one passage ID in relevant_ids")
        relevant = set(labels)
        if relevant - corpus.keys():
            raise ValueError("Unknown ID in relevance labels")

        ranked = []
        for passage, _ in retrieve(case["query"], min(k, len(ids))):
            if passage not in ids:
                raise ValueError("Retrieved text differs from corpus. Check chunking")
            ranked.append(ids[passage])
            if len(ranked) == k:
                break
        first = next((i for i, key in enumerate(ranked, 1) if key in relevant), None)
        rows.append({
            "query": case["query"],
            "ranked": ranked,
            "hit": int(first is not None),
            "recall": len(relevant.intersection(ranked)) / len(relevant),
            "reciprocal_rank": 1 / first if first else 0.0,
        })

    if not rows:
        raise ValueError("No labeled questions")
    return {
        "k": k,
        "questions": len(rows),
        "per_query": rows,
        "hit_rate_at_k": mean(row["hit"] for row in rows),
        "mean_recall_at_k": mean(row["recall"] for row in rows),
        "mrr_at_k": mean(row["reciprocal_rank"] for row in rows),
    }


class Evaluation:
    def __init__(self, retriever, generator, test_data, *, corpus=None):
        self.retriever = retriever
        self.generator = generator
        self.data = test_data
        self.corpus = corpus

    def evaluate(self, k=2):
        if self.corpus is None:
            raise ValueError("Provide corpus={passage_id: text} and relevant_ids for each query")
        results = evaluate_passages(self.corpus, self.data, self.retriever.retrieve, k)
        if self.generator is not None:
            for row in results["per_query"]:
                passages = [self.corpus[key] for key in row["ranked"]]
                row["answer"] = self.generator.generate(row["query"], passages)
        return results
