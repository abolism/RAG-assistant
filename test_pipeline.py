"""Offline regression tests. No model downloads or database server required."""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

import main
from evaluate import Evaluation
from generator import Generator
from retriever import HybridRetriever, Retriever, chunk_text


class RetrievalTests(unittest.TestCase):
    def test_overlap_bounds_and_final_chunk(self):
        for size, overlap in [(2, 2), (0, 0), (1, -1), (2, 3)]:
            with self.assertRaises(ValueError):
                chunk_text("one two three", size, overlap)
        self.assertEqual(chunk_text("a b c d", 3, 2), ["a b c", "b c d"])

    def test_no_lexical_hits_or_zero_vectors(self):
        hybrid = HybridRetriever.__new__(HybridRetriever)
        hybrid.docs = ["zero", "orthogonal", "match", "opposite"]
        hybrid.doc_embeddings = np.array([[0, 0], [0, 1], [1, 0], [-1, 0]])
        hybrid.bm25 = Mock()
        hybrid.bm25.get_scores.return_value = np.zeros(4)
        hybrid.embedder = Mock()
        hybrid.reranker = Mock()
        hybrid.reranker.predict.return_value = [0.2, 0.9]
        with np.errstate(all="raise"):
            hybrid.embedder.encode.return_value = np.array([1, 0])
            self.assertEqual(hybrid.retrieve("q", 1), [("zero", 0.9)])
            hybrid.reranker.predict.assert_called_once_with([["q", "match"], ["q", "zero"]])
            hybrid.embedder.encode.return_value = np.zeros(2)
            self.assertEqual(len(hybrid.retrieve("q", 1)), 1)
        self.assertEqual(hybrid.retrieve("q", 0), [])
        with self.assertRaises(ValueError):
            hybrid.retrieve("q", alpha=1.5)

    def test_dense_retrievers_are_isolated(self):
        chroma = Mock()
        client = chroma.Client.return_value
        with patch.dict(sys.modules, {"chromadb": chroma, "sentence_transformers": Mock()}):
            first, second = Retriever(), Retriever()
        client.delete_collection.assert_not_called()
        names = [c.kwargs["name"] for c in client.create_collection.call_args_list]
        self.assertEqual(len(set(names)), 2)
        first.collection.count.return_value = 0
        self.assertEqual(first.retrieve("empty"), [])
        with self.assertRaises(ValueError):
            second.add_documents(["a", "b"], ids=["a"])

    def test_optional_generation_is_separate_from_scoring(self):
        retriever = Mock()
        retriever.retrieve.return_value = [("The unrelated passage", 0.9)]
        generator = Mock()
        generator.generate.return_value = "The correct answer"
        corpus = {"a": "The unrelated passage", "b": "The correct answer"}
        data = [{"query": "q", "relevant_ids": ["b"], "gold": "The correct answer"}]
        result = Evaluation(retriever, generator, data, corpus=corpus).evaluate()
        self.assertEqual(result["mean_recall_at_k"], 0)
        self.assertEqual(result["per_query"][0]["answer"], "The correct answer")
        generator.generate.assert_called_once_with("q", ["The unrelated passage"])

    def test_gold_words_are_not_labels(self):
        with self.assertRaisesRegex(ValueError, "relevant_ids"):
            Evaluation(Mock(), None, [{"query": "q", "gold": "the"}],
                       corpus={"a": "the passage"}).evaluate()


class Tokens(dict):
    def to(self, device):
        return self


class GenerationTests(unittest.TestCase):
    def test_sequences_and_causal_prompt_removal(self):
        generator = Generator.__new__(Generator)
        generator.device = "cpu"
        generator.tokenizer = Mock()
        generator.tokenizer.return_value = Tokens(input_ids=np.array([[1, 2]]))
        generator.model = Mock()
        generator.model.generate.return_value = [[1, 2, 3]]
        for causal, expected in [(False, [1, 2, 3]), (True, [3])]:
            generator.isopenai = causal
            generator.generate("question", ["plain text", ("scored passage", 0.7)])
            prompt = generator.tokenizer.call_args.args[0]
            self.assertIn("plain text\n\nscored passage", prompt)
            generator.tokenizer.decode.assert_called_with(expected, skip_special_tokens=True)
        self.assertEqual(generator.generate("no evidence", []), "I don’t know")

    def test_default_demo_uses_hybrid_and_scored_passages(self):
        with patch.object(main, "HybridRetriever") as hybrid, patch.object(main, "Generator") as gen:
            hybrid.return_value.retrieve.return_value = [("passage", 0.9)]
            with redirect_stdout(io.StringIO()):
                main.main([])
        self.assertGreater(len(hybrid.call_args.args[0]), len(main.NOTES))
        gen.return_value.generate.assert_called_with(main.QUERIES[-1], [("passage", 0.9)])

    def test_dense_eval_uses_labeled_notes_only(self):
        output = io.StringIO()
        with patch.object(main, "Retriever") as dense, patch.object(main, "Generator") as gen:
            dense.return_value.retrieve.return_value = [(main.NOTES["gradient"], 0.1)]
            with redirect_stdout(output):
                main.main(["--retriever", "dense", "--evaluate"])
        gen.assert_not_called()
        self.assertEqual(dense.return_value.add_documents.call_args.args[0], list(main.NOTES.values()))
        self.assertAlmostEqual(json.loads(output.getvalue())["mean_recall_at_k"], 1 / 3)
