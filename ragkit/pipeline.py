"""The retrieval-augmented generation pipeline."""

from typing import Dict, List, Optional

from .llm import LLM
from .vectorstore import Document, SearchResult

PROMPT_TEMPLATE = """Answer the question using only the context below. If the context does not contain the answer, say so.

Context:
{context}

Question: {question}
Answer:"""


class RAGPipeline:
    """Wire a retriever and an LLM together.

    ``ingest`` adds documents (already chunked, or raw text to be chunked by
    the caller's chosen chunker). ``query`` retrieves the top-k chunks and
    asks the LLM to answer from them. The answer always comes back with its
    sources so callers can show citations.
    """

    def __init__(self, retriever, llm: LLM, prompt_template: str = PROMPT_TEMPLATE):
        self.retriever = retriever
        self.llm = llm
        self.prompt_template = prompt_template
        self._counter = 0

    def ingest(self, texts: List[str], metadatas: Optional[List[Dict]] = None) -> List[str]:
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError("metadatas must have the same length as texts")
        ids = []
        for i, text in enumerate(texts):
            if not text or not text.strip():
                continue
            self._counter += 1
            doc_id = f"doc-{self._counter}"
            while self.retriever.contains(doc_id):
                # A retriever loaded from a snapshot can already hold ids this
                # fresh pipeline never issued; skip past them instead of
                # silently overwriting a loaded document.
                self._counter += 1
                doc_id = f"doc-{self._counter}"
            metadata = dict(metadatas[i]) if metadatas is not None else {}
            self.retriever.add(Document(id=doc_id, text=text, metadata=metadata))
            ids.append(doc_id)
        return ids

    def delete(self, document_ids: List[str]) -> List[str]:
        """Remove ingested documents by id.

        Returns the ids that were actually present and removed, so callers
        can reconcile after re-ingesting a changed source. Unknown ids are
        skipped, which makes delete safe to retry.
        """
        return [doc_id for doc_id in document_ids if self.retriever.delete(doc_id)]

    def retrieve(self, question: str, k: int = 4,
                 metadata_filter: Optional[Dict] = None) -> List[SearchResult]:
        return self.retriever.search(question, k=k, metadata_filter=metadata_filter)

    def retrieve_mmr(self, question: str, k: int = 4, fetch_k: Optional[int] = None,
                     lambda_mult: float = 0.5,
                     metadata_filter: Optional[Dict] = None) -> List[SearchResult]:
        """Retrieve with MMR diversification, when the retriever supports it.

        Retrievers with a ``search_mmr`` method (``VectorRetriever`` and
        ``HybridRetriever``) can diversify. Any other retriever raises
        ``TypeError`` here instead of silently falling back to plain search,
        so a caller never believes results were diversified when they were not.
        """
        search_mmr = getattr(self.retriever, "search_mmr", None)
        if search_mmr is None:
            raise TypeError(
                f"{type(self.retriever).__name__} does not support MMR search; "
                "use a VectorRetriever or HybridRetriever, or call retrieve() instead"
            )
        return search_mmr(question, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult,
                          metadata_filter=metadata_filter)

    def build_prompt(self, question: str, sources: List[SearchResult]) -> str:
        context = "\n".join(f"- {result.document.text}" for result in sources)
        return self.prompt_template.format(context=context or "(none)", question=question)

    def query(self, question: str, k: int = 4,
              metadata_filter: Optional[Dict] = None) -> Dict:
        sources = self.retrieve(question, k=k, metadata_filter=metadata_filter)
        return self._answer(question, sources)

    def query_mmr(self, question: str, k: int = 4, fetch_k: Optional[int] = None,
                  lambda_mult: float = 0.5,
                  metadata_filter: Optional[Dict] = None) -> Dict:
        """Query with MMR-diversified sources. Same result shape as ``query``."""
        sources = self.retrieve_mmr(question, k=k, fetch_k=fetch_k,
                                    lambda_mult=lambda_mult, metadata_filter=metadata_filter)
        return self._answer(question, sources)

    def _answer(self, question: str, sources: List[SearchResult]) -> Dict:
        prompt = self.build_prompt(question, sources)
        answer = self.llm.generate(prompt)
        return {
            "answer": answer,
            "sources": [
                {
                    "id": result.document.id,
                    "text": result.document.text,
                    "score": round(result.score, 4),
                    "metadata": result.document.metadata,
                }
                for result in sources
            ],
            "prompt": prompt,
        }
