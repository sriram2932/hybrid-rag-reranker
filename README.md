# Hybrid RAG Reranker

I kept running into the same problem when I searched my own notes: keyword search misses the words I did not use, and vector search misses the exact terms that matter. So I built a small search that does both, then reranks the results before answering. It searches a set of short construction and quantity surveying docs I wrote myself, and answers with citations to the docs it used.

## What it does

- **BM25 keyword search**, written from scratch with the standard library. No search library, just the formula.
- **TF-IDF vector search** with scikit-learn, ranked by cosine similarity. It runs locally, with no external service.
- **Reciprocal rank fusion** combines the two rankings, so a doc that ranks well in both beats a doc that ranks well in only one.
- **Reranking** scores the top 5 fused results with a weighted blend: 40 percent BM25, 40 percent vector score, 20 percent exact term overlap. Each signal is normalised to 0-1 first, so none of them swamps the others just by being on a bigger scale.
- **Answering with citations.** The answer cites the docs it came from, like [1] and [2]. If nothing in the docs answers the question, it says so instead of inventing an answer.

## The local stub, honestly

By default there is no language model in this repo at all. The answer comes from a deterministic local stub that stitches together the first sentence of each retrieved doc and cites it. That is enough to show the retrieval and reranking working end to end, and it keeps the demo offline and free.

What the stub can do: show that retrieval, fusion, reranking, and citation formatting all work. What it cannot do: understand a question, reason, or write new text beyond the sentences it pulls from the docs. Do not mistake the stub output for a model answer.

If you want a real model, set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` and the pipeline will use any OpenAI-compatible chat completions endpoint instead. The key is read from the environment only. It is never written to a file, never printed, and never committed. With no key set, the stub is used and nothing leaves your machine.

## Sample data

The folder `data/docs/` holds 9 short plain-text docs I wrote for this demo: progress claims, retention, variation orders, concrete curing, BOQ measurement, site safety, tendering, preliminaries, and defects liability. They are sample docs, not from a real project or a real client. Treat them as practice data.

## How to run it

You need Python 3.10 or newer.

Install the dependencies:

```bash
pip install -r requirements.txt
```

Ask a question:

```bash
python -m rag ask "What is retention?"
```

That prints an answer with citations, then the ranked sources with their scores. Try it with a question the docs actually cover, like "How does concrete curing work?" or "What is a variation order?".

Just search, without an answer:

```bash
python -m rag search "retention money held back"
```

That shows the ranked docs with the BM25, vector, fusion, overlap, and rerank scores for each one, so you can see how the ranking was built. Use `--top` to change how many results you get:

```bash
python -m rag search "progress claim" --top 3
python -m rag ask "When is retention released?" --top 2
```

## Using a real model

```bash
export LLM_BASE_URL="https://your-endpoint.example.com/v1"
export LLM_API_KEY="your-key-here"
export LLM_MODEL="your-model-name"
python -m rag ask "What is a variation order?"
```

The CLI prints which client answered at the bottom, so you can always tell whether the stub or a remote model wrote the answer.

## Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

27 tests, covering BM25 ranking, vector search, fusion, reranking order, citations, the pipeline, and the CLI. The pipeline tests use small inline docs so they check the code, not a file that happened to be lying around, and one test loads the real sample docs to check they are all there.

## Scope, honestly

This is a demo search and answering tool for a portfolio, not a production RAG system. The corpus is 9 short docs, the vector search is TF-IDF rather than embeddings, and the reranker is a fixed weighted blend rather than a trained cross-encoder. The retrieval, fusion, and reranking are real, and they are the point: they show how keyword and vector search can be combined and ranked before an answer is written.
