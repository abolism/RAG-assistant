# RAG assistant

The default demo retrieves passages from the bundled deep learning notes and
`sample_text.txt`. It combines BM25 and cosine scores, reranks candidates with
a cross-encoder, and prints the passages alongside a FLAN-T5 answer. To use
dense retrieval with Chroma instead, select `--retriever dense`.

## Run the demo

In a Python virtual environment with PyTorch installed, run the following
from the repository root. The first model-backed run downloads pretrained
weights. Chroma is only needed for dense retrieval.

```sh
python -m pip install numpy rank-bm25 sentence-transformers transformers sentencepiece chromadb
python main.py
python main.py --retriever dense
```

Hybrid results show cross-encoder scores (higher ranks first). Dense results
show cosine distances (lower ranks first). Their numeric scales differ.

## Check retrieval

```sh
python main.py --evaluate
python main.py --retriever dense --evaluate
```

These commands skip generation and use three labeled example questions over
the same note passages. This is a smoke test. The two retrievers use different
embeddings, so the results cannot isolate the effect of reranking.

To evaluate new data, pass `corpus={passage_id: text}` to `Evaluation` and
provide a `query` and a list of `relevant_ids` for every example. Each passage
must have distinct text identical to the indexed chunk. A gold answer alone
cannot identify which passages are relevant.

At cutoff k, hit rate counts queries with a relevant result, mean recall
averages the fraction of labeled passages found per query, and MRR averages
the reciprocal rank of the first relevant passage, with zero for a miss.
These metrics do not measure generated answer quality.

## Run offline tests

```sh
python -m pip install numpy
python -m unittest -v
```

Tests use small arrays and stand-ins for model and database calls.
