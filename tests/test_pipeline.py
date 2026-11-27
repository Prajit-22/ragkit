import unittest

from ragkit import (BM25Retriever, CallableLLM, Document, EchoLLM,
                    HashingEmbedder, InMemoryVectorStore, RAGPipeline,
                    VectorRetriever, sentence_chunks)

CORPUS = [
    "RAG combines retrieval with generation. The retriever finds relevant chunks. The LLM answers using only those chunks.",
    "BM25 is a lexical ranking function. It uses term frequency and inverse document frequency. It needs no embeddings.",
    "Vector search embeds text into dense vectors. Cosine similarity compares them. It captures semantic similarity.",
]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        chunks = []
        for doc in CORPUS:
            chunks.extend(sentence_chunks(doc, max_sentences=2, overlap_sentences=0))
        self.ids = self.pipe.ingest(chunks)

    def test_ingest_assigns_ids_and_skips_blanks(self):
        self.assertEqual(len(self.ids), 6)
        self.assertEqual(self.pipe.ingest(["", "   "]), [])

    def test_query_returns_answer_with_cited_sources(self):
        out = self.pipe.query("How does BM25 use term frequency to rank documents?", k=2)
        self.assertIn("BM25", out["answer"])
        self.assertGreaterEqual(len(out["sources"]), 1)
        self.assertIn("term frequency", out["sources"][0]["text"])
        self.assertIn("Context:", out["prompt"])
        self.assertIn("How does BM25 use term frequency to rank documents?", out["prompt"])

    def test_no_context_answer_is_honest(self):
        out = self.pipe.query("What is the airspeed of a swallow?", k=1)
        # EchoLLM still has a context block; force the empty case instead.
        empty_pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        out = empty_pipe.query("anything at all")
        self.assertEqual(out["answer"], "I don't have enough context to answer that.")
        self.assertEqual(out["sources"], [])

    def test_custom_llm_receives_built_prompt(self):
        seen = {}

        def fake_llm(prompt):
            seen["prompt"] = prompt
            return "canned answer"

        pipe = RAGPipeline(BM25Retriever(), CallableLLM(fake_llm))
        pipe.ingest(["The capital of France is Paris."])
        out = pipe.query("What is the capital of France?")
        self.assertEqual(out["answer"], "canned answer")
        self.assertIn("The capital of France is Paris.", seen["prompt"])

    def test_metadata_flows_through_ingest(self):
        pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        pipe.ingest(["alpha content"], metadatas=[{"source": "handbook.pdf"}])
        out = pipe.query("alpha", k=1)
        self.assertEqual(out["sources"][0]["metadata"], {"source": "handbook.pdf"})


class IngestMetadataTests(unittest.TestCase):
    def test_mismatched_metadata_length_is_rejected_before_anything_is_added(self):
        pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        with self.assertRaisesRegex(ValueError, "same length"):
            pipe.ingest(["alpha", "beta"], [{"source": "a"}])
        self.assertEqual(pipe.retrieve("alpha"), [])
        self.assertEqual(pipe.ingest(["alpha"]), ["doc-1"])

    def test_metadata_is_copied_per_document(self):
        pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        shared = {"source": "notes"}
        pipe.ingest(["alpha one", "alpha two"], [shared, shared])
        shared["source"] = "changed"
        sources = pipe.query("alpha", k=2)["sources"]
        self.assertEqual([s["metadata"] for s in sources], [{"source": "notes"}] * 2)

    def test_documents_without_metadata_get_independent_dicts(self):
        pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        pipe.ingest(["alpha one", "alpha two"])
        first, second = [r.document for r in pipe.retrieve("alpha", k=2)]
        first.metadata["tag"] = "x"
        self.assertEqual(second.metadata, {})


if __name__ == "__main__":
    unittest.main()


class PipelineDeleteTests(unittest.TestCase):
    def setUp(self):
        from ragkit import HashingEmbedder, HybridRetriever, VectorRetriever
        self.pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        self.ids = self.pipe.ingest([
            "Python lists preserve insertion order.",
            "BM25 ranks documents by term frequency.",
            "Cosine similarity compares vector directions.",
        ])
        hybrid = HybridRetriever(
            BM25Retriever(), VectorRetriever(HashingEmbedder(dimensions=64))
        )
        self.hybrid_pipe = RAGPipeline(hybrid, EchoLLM())
        self.hybrid_ids = self.hybrid_pipe.ingest([
            "Python lists preserve insertion order.",
            "BM25 ranks documents by term frequency.",
        ])

    def test_delete_returns_only_ids_that_existed(self):
        self.assertEqual(
            self.pipe.delete([self.ids[0], "doc-999", self.ids[2]]),
            [self.ids[0], self.ids[2]],
        )

    def test_deleted_document_stops_appearing_in_retrieval(self):
        self.pipe.delete([self.ids[0]])
        texts = [r.document.text for r in self.pipe.retrieve("insertion order", k=3)]
        self.assertNotIn("Python lists preserve insertion order.", texts)

    def test_deleting_everything_restores_honest_empty_answer(self):
        self.pipe.delete(self.ids)
        out = self.pipe.query("insertion order")
        self.assertEqual(out["answer"], "I don't have enough context to answer that.")
        self.assertEqual(out["sources"], [])

    def test_delete_is_idempotent(self):
        self.assertEqual(self.pipe.delete([self.ids[1]]), [self.ids[1]])
        self.assertEqual(self.pipe.delete([self.ids[1]]), [])

    def test_delete_works_through_hybrid_retriever(self):
        self.assertEqual(self.hybrid_pipe.delete([self.hybrid_ids[0]]), [self.hybrid_ids[0]])
        texts = [r.document.text for r in self.hybrid_pipe.retrieve("insertion order", k=2)]
        self.assertNotIn("Python lists preserve insertion order.", texts)
        self.assertEqual(len(self.hybrid_pipe.retriever.lexical), 1)
        self.assertEqual(len(self.hybrid_pipe.retriever.dense), 1)
class PipelineMmrTests(unittest.TestCase):
    def setUp(self):
        self.pipe = RAGPipeline(VectorRetriever(HashingEmbedder()), EchoLLM())
        self.pipe.ingest([
            "A rollback plan lets a failed deploy revert quickly.",
            "A rollback plan lets a failed deploy revert quickly and safely.",
            "A rollback plan lets a failed deploy revert quickly and safely every time.",
            "Composting turns kitchen scraps into garden soil.",
        ])

    def test_query_mmr_diversifies_near_duplicate_sources(self):
        plain = self.pipe.query("deploy rollback plan", k=2)["sources"]
        self.assertTrue(all("rollback" in s["text"] for s in plain))
        mmr = self.pipe.query_mmr("deploy rollback plan", k=2, lambda_mult=0.3)["sources"]
        self.assertIn("Composting turns kitchen scraps into garden soil.",
                      [s["text"] for s in mmr])

    def test_query_mmr_result_shape_matches_query(self):
        out = self.pipe.query_mmr("deploy rollback plan", k=2)
        self.assertEqual(sorted(out.keys()), ["answer", "prompt", "sources"])
        self.assertTrue(out["answer"])
        self.assertEqual({"id", "text", "score", "metadata"},
                         set(out["sources"][0].keys()))
        self.assertIn("Context:", out["prompt"])

    def test_retrieve_mmr_lambda_one_matches_plain_ordering(self):
        plain = [r.document.id for r in self.pipe.retrieve("deploy rollback plan", k=2)]
        mmr = [r.document.id for r in
               self.pipe.retrieve_mmr("deploy rollback plan", k=2, lambda_mult=1.0)]
        self.assertEqual(plain, mmr)

    def test_retrieve_mmr_rejects_fetch_k_below_k(self):
        with self.assertRaisesRegex(ValueError, "fetch_k"):
            self.pipe.retrieve_mmr("deploy rollback plan", k=2, fetch_k=1)

    def test_query_mmr_works_through_hybrid_retriever(self):
        from ragkit import HybridRetriever
        hybrid_pipe = RAGPipeline(
            HybridRetriever(BM25Retriever(), VectorRetriever(HashingEmbedder())),
            EchoLLM(),
        )
        hybrid_pipe.ingest([
            "A rollback plan lets a failed deploy revert quickly.",
            "A rollback plan lets a failed deploy revert quickly and safely.",
            "A rollback plan lets a failed deploy revert quickly and safely every time.",
            "Composting turns kitchen scraps into garden soil.",
        ])
        plain = hybrid_pipe.query("deploy rollback plan", k=2)["sources"]
        self.assertTrue(all("rollback" in s["text"] for s in plain))
        mmr = hybrid_pipe.query_mmr("deploy rollback plan", k=2, lambda_mult=0.3)["sources"]
        self.assertIn("Composting turns kitchen scraps into garden soil.",
                      [s["text"] for s in mmr])

    def test_mmr_requires_a_capable_retriever(self):
        bm_pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        bm_pipe.ingest(["alpha beta gamma"])
        with self.assertRaisesRegex(TypeError, "does not support MMR"):
            bm_pipe.query_mmr("alpha")

    def test_query_mmr_honors_metadata_filter(self):
        pipe = RAGPipeline(VectorRetriever(HashingEmbedder()), EchoLLM())
        pipe.ingest(
            ["Rollback plans revert failed deploys.", "Rollback plans undo bad releases."],
            metadatas=[{"team": "sre"}, {"team": "platform"}],
        )
        out = pipe.query_mmr("rollback plans", k=2, metadata_filter={"team": "sre"})
        self.assertEqual(len(out["sources"]), 1)
        self.assertEqual(out["sources"][0]["metadata"], {"team": "sre"})


class PipelineIngestIdCollisionTests(unittest.TestCase):
    """A pipeline over a retriever loaded from a snapshot must not reuse the
    snapshot's doc ids - before this, a fresh pipeline's counter restarted at
    doc-1 and ingest silently overwrote loaded documents."""

    def test_ingest_after_bm25_snapshot_skips_loaded_ids(self):
        pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        pipe.ingest(["alpha first document", "beta second document"])
        snapshot = pipe.retriever.to_dict()

        loaded = BM25Retriever.from_dict(snapshot)
        new_pipe = RAGPipeline(loaded, EchoLLM())
        new_ids = new_pipe.ingest(["gamma third document"])

        self.assertEqual(new_ids, ["doc-3"])
        self.assertEqual(len(loaded), 3)
        # The loaded documents were not overwritten.
        self.assertEqual(loaded.to_dict()["documents"][0]["text"], "alpha first document")
        results = loaded.search("alpha first", k=3)
        self.assertEqual(results[0].document.id, "doc-1")

    def test_ingest_after_vector_snapshot_skips_loaded_ids(self):
        pipe = RAGPipeline(VectorRetriever(HashingEmbedder()), EchoLLM())
        pipe.ingest(["alpha first document", "beta second document"])
        snapshot = pipe.retriever.store.to_dict()

        store = InMemoryVectorStore.from_dict(snapshot)
        new_pipe = RAGPipeline(VectorRetriever(HashingEmbedder(), store), EchoLLM())
        new_ids = new_pipe.ingest(["gamma third document"])

        self.assertEqual(new_ids, ["doc-3"])
        self.assertEqual(len(store), 3)
        self.assertEqual(store.get("doc-1").text, "alpha first document")

    def test_ids_stay_monotonic_after_skipping(self):
        retriever = BM25Retriever()
        retriever.add(Document("doc-1", "pre-existing document", {}))
        pipe = RAGPipeline(retriever, EchoLLM())
        self.assertEqual(pipe.ingest(["new one"]), ["doc-2"])
        self.assertEqual(pipe.ingest(["new two"]), ["doc-3"])

    def test_deleted_id_is_safe_to_reissue(self):
        pipe = RAGPipeline(BM25Retriever(), EchoLLM())
        pipe.ingest(["alpha first document"])
        pipe.delete(["doc-1"])
        # Counter already advanced past doc-1, so the next id is doc-2; the
        # skip loop only matters for ids a loaded retriever still holds.
        self.assertEqual(pipe.ingest(["beta second document"]), ["doc-2"])
