# ragkit

A small, dependency-free retrieval-augmented generation (RAG) toolkit for
Python. Chunking, BM25 lexical retrieval, vector retrieval over pluggable
embedders, reciprocal-rank-fusion hybrid search, and a pipeline that answers
with cited sources - all in plain stdlib Python, all covered by tests.

No vendor SDKs, no model downloads, no API keys required to learn, test, or
demo. Plug in your own embedder or LLM by implementing a one-method protocol.

## Why

Most RAG examples either call a hosted API end-to-end or pull in hundreds of
megabytes of dependencies before the first retrieval runs. ragkit keeps the
pipeline shape identical to production systems - chunk, index, retrieve,
generate - while staying runnable anywhere Python runs, including CI.

## Features

- **Chunking** - fixed-size windows with overlap, or sentence-aware chunks that never split a sentence.
- **BM25 retriever** - Okapi BM25 with document-length normalization and metadata filters. Snapshots save to and load from JSON, so a lexical index survives between runs.
- **Vector retriever** - in-memory cosine-similarity store over any embedder; ships with deterministic `HashingEmbedder` and corpus-fit `TfIdfEmbedder`. Stores snapshot to and load from JSON, so an index survives between runs.
- **MMR diversification** - maximal marginal relevance on vector or hybrid search trades a tunable share of relevance for diversity, so near-duplicate chunks stop filling the top-k.
- **Hybrid retriever** - reciprocal rank fusion over lexical + dense rankings, with MMR diversification over the fused ranking. The whole hybrid snapshots to and loads from one JSON file.
- **RAG pipeline** - ingest, delete, retrieve (plain or MMR-diversified where the retriever supports it), prompt-build, generate; every answer carries its source chunks and scores for citation.
- **Pluggable LLM** - one-method protocol; `EchoLLM` answers offline for tests and demos.

## Quick start

Requires Python 3.9+. No dependencies to install.

```bash
git clone https://github.com/Prajit-22/ragkit.git
cd ragkit
python examples/quickstart.py
```

```python
from ragkit import BM25Retriever, EchoLLM, RAGPipeline, sentence_chunks

pipe = RAGPipeline(BM25Retriever(), EchoLLM())
for doc in open("my_notes.txt"):
    pipe.ingest(sentence_chunks(doc))

result = pipe.query("What did I write about deployment?")
print(result["answer"])
for source in result["sources"]:
    print(f"  [{source['score']}] {source['text'][:80]}")
```

## Plugging in a real embedder or LLM

```python
from ragkit import CallableLLM, RAGPipeline, VectorRetriever

class MyEmbedder:
    dimensions = 1536
    def embed(self, text):
        return my_embedding_api(text)  # any provider

pipe = RAGPipeline(
    VectorRetriever(MyEmbedder()),
    CallableLLM(lambda prompt: my_llm_api(prompt)),
)
```

## Project layout

```
ragkit/
  chunking.py      fixed-size and sentence-aware chunkers
  embeddings.py    Embedder protocol, HashingEmbedder, TfIdfEmbedder
  vectorstore.py   in-memory cosine-similarity store
  retrieval.py     BM25Retriever, VectorRetriever, HybridRetriever (RRF)
  llm.py           LLM protocol, EchoLLM, CallableLLM
  pipeline.py      RAGPipeline: ingest -> retrieve -> prompt -> answer
tests/             121 unittest tests, stdlib only
examples/          offline end-to-end demo with a small markdown corpus
```

## Running the tests

```bash
python -m unittest discover -s tests
```

## Design notes

- `EchoLLM` answers extractively from the retrieved context, so tests and demos are deterministic and can never hallucinate. It quotes the first sentence of the context block, which runs from the first `Context:` to the last `Question:` line of the prompt; only the `- ` bullet prefix is removed, so values such as `-40` survive intact.
- `HashingEmbedder` uses feature hashing over tokens - retrieval quality is below a neural embedder, but the interface and pipeline are identical, so swapping in a real embedder is a two-line change.
- BM25 filters out zero-score documents; vector search returns nearest neighbors by cosine similarity; the hybrid retriever fuses both rankings with reciprocal rank fusion (k=60).

### Retriever boundaries

`VectorRetriever(embedder, store=store)` uses the exact store you pass in,
including an empty store. Adding or deleting through the retriever changes
that same store. Omit `store` to get a fresh, independent in-memory store.

All vectors in a store must share one dimension: `add` rejects a mismatched
vector at insert time with a clear error instead of failing mid-search.
Replacing the only stored vector (or adding after deleting all) re-dimensions
the store.

`VectorRetriever.search_mmr` (and the store's `search_mmr`) applies maximal
marginal relevance over a plain top-`fetch_k` candidate pool: each pick
maximizes `lambda_mult * relevance - (1 - lambda_mult) * redundancy`, where
redundancy is the candidate's highest similarity to anything already picked.
`lambda_mult` ranges 0..1 (default 0.5); `lambda_mult=1` reproduces plain
search ordering, and lower values push near-duplicates out of the results.
`fetch_k` defaults to `max(k * 4, 20)` and must be at least `k`. Returned
scores stay cosine similarity to the query - lambda changes the selection,
not what a score means. Metadata filters restrict the candidate pool.
`RAGPipeline.retrieve_mmr` and `RAGPipeline.query_mmr` expose the same
diversification at the pipeline level; a retriever without `search_mmr`
raises `TypeError` there instead of silently degrading to plain search.

`InMemoryVectorStore.save(path)` / `InMemoryVectorStore.load(path)` persist a
store as JSON. Documents travel with their vectors, so a loaded store is
searchable without an embedder; loading re-runs the dimension check, and a
wrong-version or malformed snapshot raises `ValueError`.

`BM25Retriever.save(path)` / `BM25Retriever.load(path)` persist a lexical
index the same way. Only documents and the `k1`/`b` tuning travel; loading
rebuilds the inverted index through the normal add path, so term statistics
always match the documents. A wrong-version, mistuned, or malformed snapshot
raises `ValueError`, and a missing file raises the usual `OSError`.

`HybridRetriever.save(path)` / `HybridRetriever.load(path, embedder)` persist
both halves plus `rrf_k` as one file, so the two sides can never drift into
separate, mismatched snapshots. The embedder argument serves future adds and
dense-side queries; the loaded vectors are searchable as they are. Loading
rejects a snapshot whose lexical and dense halves hold different documents,
and otherwise applies the same version and shape checks as the single-side
snapshots above.

Ingest ids are collision-safe across snapshots. `RAGPipeline` numbers new
documents `doc-N` from a local counter, and every retriever now answers
`contains(document_id)`. When a pipeline sits on a retriever loaded from a
snapshot, ingest skips past ids the snapshot already holds instead of
silently overwriting a loaded document; within one pipeline the counter
keeps moving forward, so ids stay unique and monotonic.

All retrievers require `k > 0`. `HybridRetriever` requires `rrf_k >= 0`;
the default is 60. A zero constant is valid, but weights the first rank more
heavily. Hybrid metadata filters apply to both component rankings.

## Agent Skill

This repo also ships as a portable Agent Skill at
[`skill/doc-qa-toolkit/`](skill/doc-qa-toolkit) - a document Q&A CLI
(`index` / `ask` / `status` / `reset`) plus the vendored toolkit, an offline
9-check selftest, and SKILL.md instructions for AI agents. Works offline by
default; no API keys required.

## License

MIT

### Tokenization

`tokenize` lowercases, NFC-normalizes, and keeps letters, digits, combining
marks, and apostrophes from any script, so accented Latin text and Indic
scripts index as whole words. Scripts written without spaces (Chinese,
Japanese) come back as one token per unbroken run; supply your own segmenter
if you need word-level matching there. BM25 and the hashing and TF-IDF
embedders all share this tokenizer.

### Chunking and ingest rules

Chunkers never emit a trailing chunk that is wholly contained in the previous
one: once a window reaches the end of the text (or the last sentence), chunking
stops, so overlap does not produce duplicate retrieval hits. `RAGPipeline.ingest`
requires `metadatas` to match `texts` in length (otherwise `ValueError`, before
anything is added) and stores a copy of each metadata dict.
`RAGPipeline.delete` removes ingested documents by id and returns the ids it
actually removed, so it is safe to retry and easy to reconcile after
re-ingesting a changed source.
