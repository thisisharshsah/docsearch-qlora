import math

from docsearch.reranking import CrossEncoderReranker, RerankStats


class FakeCrossEncoder:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.model = None

    def predict(self, pairs, batch_size=32, show_progress_bar=False):
        self.calls.append(
            {
                "pairs": list(pairs),
                "batch_size": batch_size,
                "show_progress_bar": show_progress_bar,
            }
        )
        return [len(doc) / (1 + len(query)) for query, doc in pairs]


def test_cross_encoder_scores_and_reranks() -> None:
    model = FakeCrossEncoder()
    reranker = CrossEncoderReranker(model, batch_size=8)
    stats = RerankStats()
    corpus = {"d1": "short", "d2": "a much longer document", "d3": "mid"}
    run = reranker.rerank({"q1": ["d1", "d2", "d3"]}, {"q1": "q"}, corpus, stats)

    assert set(run["q1"]) == {"d1", "d2", "d3"}
    assert all(math.isfinite(score) for score in run["q1"].values())
    assert run["q1"]["d2"] > run["q1"]["d1"]
    assert model.calls[0]["batch_size"] == 8
    assert model.calls[0]["show_progress_bar"] is False
    summary = stats.summary()
    assert summary["queries"] == 1 and summary["pairs"] == 3
