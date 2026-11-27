"""Retrievers: BM25 lexical search, vector search, and hybrid fusion."""

import json
import math
from collections import Counter
from typing import Dict, List, Optional, Sequence

from .embeddings import Embedder, tokenize
from .vectorstore import (Document, InMemoryVectorStore, SearchResult,
                          cosine_similarity)


class BM25Retriever:
    """Okapi BM25 over an in-memory corpus. No embeddings required."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._documents: Dict[str, Document] = {}
        self._term_freqs: Dict[str, Counter] = {}
        self._doc_lengths: Dict[str, int] = {}
        self._doc_freq: Counter = Counter()
        self._avg_length = 0.0

    def __len__(self) -> int:
        return len(self._documents)

    def add(self, document: Document) -> None:
        if document.id in self._documents:
            self.delete(document.id)
        tokens = tokenize(document.text)
        self._documents[document.id] = document
        self._term_freqs[document.id] = Counter(tokens)
        self._doc_lengths[document.id] = len(tokens)
        for token in set(tokens):
            self._doc_freq[token] += 1
        self._recompute_avg()

    def delete(self, document_id: str) -> bool:
        if document_id not in self._documents:
            return False
        for token in self._term_freqs[document_id]:
            self._doc_freq[token] -= 1
            if self._doc_freq[token] <= 0:
                del self._doc_freq[token]
        del self._documents[document_id]
        del self._term_freqs[document_id]
        del self._doc_lengths[document_id]
        self._recompute_avg()
        return True

    def contains(self, document_id: str) -> bool:
        return document_id in self._documents

    def to_dict(self) -> Dict:
        """Snapshot documents and tuning as plain JSON-serializable data.

        Only documents, ``k1`` and ``b`` travel; the inverted index is
        rebuilt by :meth:`from_dict` through the normal ``add`` path, so a
        snapshot can never drift from the index it loads into.
        """
        return {
            "version": 1,
            "k1": self.k1,
            "b": self.b,
            "documents": [
                {"id": document.id, "text": document.text,
                 "metadata": document.metadata}
                for document in self._documents.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "BM25Retriever":
        """Rebuild a retriever from :meth:`to_dict` output.

        Every entry goes back through ``add``, so term frequencies,
        document frequencies, and the average length are recomputed
        exactly as if the documents had been indexed live; a malformed
        snapshot raises ValueError instead of producing a half-loaded
        retriever.
        """
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("not a ragkit BM25 snapshot (expected version 1)")
        documents = data.get("documents")
        if not isinstance(documents, list):
            raise ValueError("snapshot is missing its documents list")
        try:
            retriever = cls(k1=data["k1"], b=data["b"])
        except (KeyError, TypeError):
            raise ValueError("snapshot is missing its k1/b tuning")
        for entry in documents:
            try:
                document = Document(
                    id=entry["id"],
                    text=entry["text"],
                    metadata=dict(entry.get("metadata") or {}),
                )
            except (KeyError, TypeError):
                raise ValueError("snapshot has a malformed document entry")
            retriever.add(document)
        return retriever

    def save(self, path: str) -> None:
        """Write the retriever to a JSON file (see :meth:`load`)."""
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle)

    @classmethod
    def load(cls, path: str) -> "BM25Retriever":
        """Load a retriever written by :meth:`save`. A missing or unreadable
        file raises the usual OSError; bad JSON or a wrong shape raises
        ValueError."""
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def search(self, query: str, k: int = 4,
               metadata_filter: Optional[Dict] = None) -> List[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive")
        scored = []
        for doc_id, document in self._documents.items():
            if metadata_filter and not all(
                document.metadata.get(key) == value for key, value in metadata_filter.items()
            ):
                continue
            score = self._score(query, doc_id)
            if score > 0:
                scored.append(SearchResult(document, score))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def _score(self, query: str, doc_id: str) -> float:
        n_docs = len(self._documents)
        score = 0.0
        term_freqs = self._term_freqs[doc_id]
        doc_len = self._doc_lengths[doc_id]
        for token in set(tokenize(query)):
            tf = term_freqs.get(token, 0)
            if tf == 0:
                continue
            df = self._doc_freq.get(token, 0)
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            norm = 1 - self.b + self.b * doc_len / max(self._avg_length, 1e-9)
            score += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return score

    def _recompute_avg(self) -> None:
        lengths = self._doc_lengths.values()
        self._avg_length = sum(lengths) / len(lengths) if lengths else 0.0


class VectorRetriever:
    """Dense retrieval over an InMemoryVectorStore using any Embedder."""

    def __init__(self, embedder: Embedder, store: Optional[InMemoryVectorStore] = None):
        self.embedder = embedder
        self.store = store if store is not None else InMemoryVectorStore()

    def __len__(self) -> int:
        return len(self.store)

    def add(self, document: Document) -> None:
        self.store.add(document, self.embedder.embed(document.text))

    def delete(self, document_id: str) -> bool:
        return self.store.delete(document_id)

    def contains(self, document_id: str) -> bool:
        return self.store.contains(document_id)

    def search(self, query: str, k: int = 4,
               metadata_filter: Optional[Dict] = None) -> List[SearchResult]:
        return self.store.search(self.embedder.embed(query), k=k, metadata_filter=metadata_filter)

    def search_mmr(self, query: str, k: int = 4, fetch_k: Optional[int] = None,
                   lambda_mult: float = 0.5, metadata_filter: Optional[Dict] = None) -> List[SearchResult]:
        """MMR search: diversify the top-k against near-duplicate chunks."""
        return self.store.search_mmr(self.embedder.embed(query), k=k, fetch_k=fetch_k,
                                     lambda_mult=lambda_mult, metadata_filter=metadata_filter)


class HybridRetriever:
    """Reciprocal-rank fusion of a lexical and a dense retriever."""

    def __init__(self, lexical: BM25Retriever, dense: VectorRetriever, rrf_k: int = 60):
        if rrf_k < 0:
            raise ValueError("rrf_k must be nonnegative")
        self.lexical = lexical
        self.dense = dense
        self.rrf_k = rrf_k

    def add(self, document: Document) -> None:
        self.lexical.add(document)
        self.dense.add(document)

    def delete(self, document_id: str) -> bool:
        return self.lexical.delete(document_id) | self.dense.delete(document_id)

    def contains(self, document_id: str) -> bool:
        # Either side holding the id is enough: re-adding it would overwrite
        # that side's entry, so the id is not safe to reuse.
        return self.lexical.contains(document_id) or self.dense.contains(document_id)

    def search(self, query: str, k: int = 4,
               metadata_filter: Optional[Dict] = None) -> List[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive")
        return self._fuse(query, per_side_k=k * 2, metadata_filter=metadata_filter)[:k]

    def _fuse(self, query: str, per_side_k: int,
              metadata_filter: Optional[Dict]) -> List[SearchResult]:
        """Reciprocal-rank fusion over both sides' top-``per_side_k`` rankings."""
        fused: Dict[str, float] = {}
        documents: Dict[str, Document] = {}
        for retriever in (self.lexical, self.dense):
            for rank, result in enumerate(retriever.search(query, k=per_side_k, metadata_filter=metadata_filter)):
                doc_id = result.document.id
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                documents[doc_id] = result.document
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        return [SearchResult(documents[doc_id], score) for doc_id, score in ranked]

    def search_mmr(self, query: str, k: int = 4, fetch_k: Optional[int] = None,
                   lambda_mult: float = 0.5,
                   metadata_filter: Optional[Dict] = None) -> List[SearchResult]:
        """MMR diversification over the fused ranking.

        Candidates come from a fused search widened to ``fetch_k``; each pick
        then maximizes ``lambda_mult * relevance - (1 - lambda_mult) *
        redundancy``, where relevance is the candidate's fused score divided
        by the pool's best (raw RRF scores are tiny next to a cosine value,
        so without normalizing lambda would barely move the selection) and
        redundancy is the candidate's highest dense-side cosine similarity
        to anything already picked. Returned scores stay the fused RRF
        scores - lambda changes the selection, not what a score means.

        ``lambda_mult=1`` selects on fused score alone, which reproduces
        plain ``search`` ordering exactly: widening the per-side pool only
        admits candidates ranked below every candidate the narrower pool
        already held, so the top-k is unchanged.

        A candidate the dense side does not hold (possible only when the two
        sides were populated separately) gets zero redundancy rather than
        failing the search.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError("lambda_mult must be between 0 and 1")
        if fetch_k is None:
            fetch_k = max(k * 4, 20)
        if fetch_k < k:
            raise ValueError("fetch_k must be >= k")
        pool = self._fuse(query, per_side_k=max(fetch_k, k * 2),
                          metadata_filter=metadata_filter)[:fetch_k]
        if not pool:
            return []
        best = pool[0].score
        # Same-package access (see from_dict): redundancy needs the dense
        # vectors, which VectorRetriever does not expose per id.
        vectors = {result.document.id: self.dense.store._vectors.get(result.document.id)
                   for result in pool}
        selected: List[SearchResult] = []
        selected_vectors: List[List[float]] = []
        while pool and len(selected) < k:
            best_index, best_value = 0, None
            for i, result in enumerate(pool):
                relevance = result.score / best if best > 0 else 0.0
                vector = vectors[result.document.id]
                redundancy = 0.0
                if vector is not None and selected_vectors:
                    redundancy = max(cosine_similarity(vector, chosen)
                                     for chosen in selected_vectors)
                value = lambda_mult * relevance - (1 - lambda_mult) * redundancy
                if best_value is None or value > best_value:
                    best_index, best_value = i, value
            chosen_result = pool.pop(best_index)
            selected.append(chosen_result)
            chosen_vector = vectors[chosen_result.document.id]
            if chosen_vector is not None:
                selected_vectors.append(chosen_vector)
        return selected

    def to_dict(self) -> Dict:
        """Snapshot both sides of the hybrid as one document.

        The lexical and dense halves travel together so a hybrid index is
        persisted atomically; ``rrf_k`` travels with them.
        """
        return {
            "version": 1,
            "rrf_k": self.rrf_k,
            "lexical": self.lexical.to_dict(),
            "dense": self.dense.store.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict, embedder: Embedder) -> "HybridRetriever":
        """Rebuild a hybrid from :meth:`to_dict` output.

        ``embedder`` serves future adds and dense-side queries; the loaded
        vectors are searchable as they are. Both halves must hold the same
        document ids - a snapshot written by :meth:`to_dict` always does -
        or the snapshot is rejected instead of loading a split-brain index.
        """
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("not a ragkit hybrid snapshot (expected version 1)")
        rrf_k = data.get("rrf_k")
        if not isinstance(rrf_k, (int, float)) or isinstance(rrf_k, bool):
            raise ValueError("snapshot is missing its rrf_k")
        lexical = BM25Retriever.from_dict(data.get("lexical"))
        store = InMemoryVectorStore.from_dict(data.get("dense"))
        # Same-package access: comparing membership needs each side's document
        # table, since contains() alone cannot enumerate ids.
        if set(lexical._documents) != set(store._documents):
            raise ValueError("hybrid snapshot sides hold different documents")
        return cls(lexical, VectorRetriever(embedder, store), rrf_k=rrf_k)

    def save(self, path: str) -> None:
        """Write the hybrid to a JSON file (see :meth:`load`)."""
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle)

    @classmethod
    def load(cls, path: str, embedder: Embedder) -> "HybridRetriever":
        """Load a hybrid written by :meth:`save`. A missing or unreadable
        file raises the usual OSError; bad JSON or a wrong shape raises
        ValueError."""
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle), embedder)
