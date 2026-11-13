"""Reranker on a tiny random Qwen3; skipped where torch/transformers aren't installed (CI)."""

import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from docsearch.reranking import RelevancePrompt, RerankStats, YesNoReranker  # noqa: E402


@pytest.fixture
def reranker(tiny_qwen3, tiny_tokenizer) -> YesNoReranker:
    prompt = RelevancePrompt("query {query} document {document}", max_doc_tokens=8)
    return YesNoReranker(tiny_qwen3, tiny_tokenizer, prompt, batch_size=2)


def test_scores_are_finite_log_odds_and_batch_invariant(reranker: YesNoReranker) -> None:
    docs = ["index funds", "bond rates rise and fall in the market", "the market", "bond"]
    small = reranker.score("what are index funds", docs)
    reranker.batch_size = 4
    big = reranker.score("what are index funds", docs)
    assert all(math.isfinite(s) for s in small)
    assert len(set(small)) == len(small)  # no saturation ties
    assert big == pytest.approx(small, abs=1e-5)  # padding must not change a score


def test_rerank_returns_every_candidate_and_stats(reranker: YesNoReranker) -> None:
    corpus = {"d1": "index funds", "d2": "bond rates rise", "d3": "the market"}
    stats = RerankStats()
    run = reranker.rerank({"q1": ["d1", "d2", "d3"]}, {"q1": "what are index funds"}, corpus, stats)
    assert set(run["q1"]) == {"d1", "d2", "d3"}
    summary = stats.summary()
    assert summary["queries"] == 1 and summary["pairs"] == 3 and summary["device"] == "cpu"
