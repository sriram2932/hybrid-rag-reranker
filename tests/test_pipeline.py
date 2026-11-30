"""Tests for the pipeline: search, ask, and citations."""


def test_search_returns_top_k_in_rank_order(pipeline):
    results = pipeline.search("retention work", top_k=2)
    assert len(results) == 2
    assert results[0]["id"] == "retention"
    assert results[0]["score"] >= results[1]["score"]


def test_search_results_carry_all_scores(pipeline):
    results = pipeline.search("concrete curing", top_k=1)
    result = results[0]
    for key in ("bm25", "vector", "fusion", "overlap", "score"):
        assert key in result
        assert result[key] >= 0


def test_ask_answer_contains_citations(pipeline):
    answer = pipeline.ask("What is retention?", top_k=2)
    assert "[1]" in answer["answer"]
    assert "[2]" in answer["answer"]


def test_ask_sources_match_citations(pipeline):
    answer = pipeline.ask("How does concrete curing work?", top_k=2)
    assert len(answer["sources"]) == 2
    assert answer["sources"][0]["id"] == "curing"
    assert answer["client"] == "local-stub"


def test_ask_with_no_match_says_so(pipeline):
    answer = pipeline.ask("zyxwvu qwerty", top_k=2)
    assert answer["sources"] == []
    assert "could not find" in answer["answer"]


def test_empty_query_returns_no_results(pipeline):
    assert pipeline.search("", top_k=3) == []
    assert pipeline.search("   ", top_k=3) == []


def test_real_docs_load_and_search():
    from rag.pipeline import RagPipeline

    pipeline = RagPipeline()
    assert len(pipeline.docs) == 9
    results = pipeline.search("retention money held back", top_k=3)
    assert results[0]["id"] == "retention"
