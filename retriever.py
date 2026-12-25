from uuid import uuid4

import numpy as np


def chunk_text(text, chunk_size=300, overlap=50):
    """Split on word boundaries, without repeating a final overlap-only chunk."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


class Retriever:
    chunk_text = staticmethod(chunk_text)

    def __init__(self):
        import chromadb
        from sentence_transformers import SentenceTransformer

        self.embedding_model = SentenceTransformer("msmarco-distilbert-base-v4")
        self.chroma_client = chromadb.Client()
        # In-memory clients can share state. Never drop another retriever's data.
        self.collection = self.chroma_client.create_collection(
            name=f"documents-{uuid4().hex}", metadata={"hnsw:space": "cosine"}
        )

    def list_documents(self):
        return self.collection.count()

    def add_documents(self, docs, ids=None, chunk_size=200, overlap=50):
        if ids is None:
            ids = [uuid4().hex for _ in range(len(docs))]
        if len(docs) != len(ids):
            raise ValueError("Provide one ID per document")

        all_chunks, all_ids = [], []
        for base_id, doc in zip(ids, docs):
            for i, chunk in enumerate(chunk_text(doc, chunk_size, overlap)):
                all_chunks.append(chunk)
                all_ids.append(f"{base_id}_chunk{i}")

        if all_chunks:
            self.collection.add(
                documents=all_chunks,
                embeddings=self.embedding_model.encode(all_chunks).tolist(),
                ids=all_ids,
            )

    def peek(self, n=5):
        results = self.collection.peek(limit=n)
        for i, (doc, doc_id) in enumerate(zip(results["documents"], results["ids"])):
            print(f"[{i}] {doc_id}: {doc[:120]}...")

    def retrieve(self, query, k=3):
        """Return (text, cosine distance) pairs in nearest-first order."""
        k = min(k, self.collection.count())
        if k <= 0:
            return []
        query_embedding = self.embedding_model.encode([query]).tolist()[0]
        results = self.collection.query(query_embeddings=[query_embedding], n_results=k)
        return list(zip(results["documents"][0], results["distances"][0]))


class HybridRetriever:
    def __init__(self, docs, embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                 reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.docs = list(docs)
        if not self.docs or any(not doc.strip() for doc in self.docs):
            raise ValueError("Hybrid retrieval requires nonempty passages")

        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.bm25 = BM25Okapi([doc.lower().split() for doc in self.docs])
        self.embedder = SentenceTransformer(embedding_model)
        self.doc_embeddings = self.embedder.encode(self.docs, convert_to_numpy=True)
        self.reranker = CrossEncoder(reranker_model)

    def retrieve(self, query, top_k=5, alpha=0.5):
        """Blend lexical and cosine scores, then rerank a wider candidate set."""
        if top_k <= 0:
            return []
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")

        bm25_scores = np.asarray(self.bm25.get_scores(query.lower().split()))
        scale = np.max(np.abs(bm25_scores))
        lexical = bm25_scores / scale if scale else np.zeros_like(bm25_scores)
        query_emb = self.embedder.encode(query, convert_to_numpy=True)
        norms = np.linalg.norm(self.doc_embeddings, axis=1) * np.linalg.norm(query_emb)
        cosine = np.divide(
            self.doc_embeddings @ query_emb, norms,
            out=np.zeros_like(norms, dtype=float), where=norms > 0,
        )
        scores = alpha * cosine + (1 - alpha) * lexical
        indices = np.argsort(-scores, kind="stable")[:2 * top_k]
        candidates = [self.docs[i] for i in indices]
        pairs = [[query, doc] for doc in candidates]
        reranked = self.reranker.predict(pairs)
        return sorted(zip(candidates, reranked), key=lambda x: x[1], reverse=True)[:top_k]
