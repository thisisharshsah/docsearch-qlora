import math

import pytest

from docsearch.evaluation import evaluate, evaluate_per_query

QRELS = {"q1": {"a": 1, "c": 1}, "q2": {"x": 1}, "q3": {"z": 1}}
RUN = {"q1": {"a": 3.0, "b": 2.0, "c": 1.0}, "q2": {"y": 2.0, "x": 1.0}}  # q3 not retrieved


def test_hand_computed_toy_run() -> None:
    ndcg_q1 = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    ndcg_q2 = (1 / math.log2(3)) / 1
    per_q = evaluate_per_query(RUN, QRELS, ["nDCG@10", "R@100", "MRR@10"])
    assert per_q["nDCG@10"]["q1"] == pytest.approx(ndcg_q1)
    assert per_q["nDCG@10"]["q2"] == pytest.approx(ndcg_q2)
    assert per_q["MRR@10"] == pytest.approx({"q1": 1.0, "q2": 0.5, "q3": 0.0})
    mean = evaluate(RUN, QRELS)
    assert mean["nDCG@10"] == pytest.approx((ndcg_q1 + ndcg_q2) / 3)  # missing query counts as 0
    assert mean["R@100"] == pytest.approx(2 / 3)
