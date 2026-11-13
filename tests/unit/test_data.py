from docsearch.data import BeirDataset, build_training_groups


def test_load_counts(tiny: BeirDataset) -> None:
    assert tiny.stats() == {
        "documents": 6,
        "queries": 4,
        "train_queries": 2,
        "train_judgements": 2,
        "dev_queries": 1,
        "dev_judgements": 1,
        "test_queries": 1,
        "test_judgements": 1,
    }
    assert tiny.split_queries("test") == {"q4": "How is a Roth IRA funded?"}


def test_contents_joins_title(tiny: BeirDataset) -> None:
    assert tiny.corpus["d1"].contents.startswith("Index funds Index funds track")
    assert tiny.corpus["d2"].contents == "A Roth IRA is funded with after-tax dollars."


def test_training_groups_negatives_and_seed(tiny: BeirDataset) -> None:
    run = {"q1": {"d1": 3.0, "d4": 2.0, "d5": 1.0}, "q2": {"d6": 2.0, "d3": 1.0}}
    a = build_training_groups(tiny, run, negatives_per_query=3, seed=7)
    b = build_training_groups(tiny, run, negatives_per_query=3, seed=7)
    assert a == b
    assert [g.qid for g in a] == ["q1", "q2"]
    for g in a:
        assert len(g.negative_ids) == 3
        assert g.positive_id not in g.negative_ids
        assert len(set(g.negative_ids)) == 3
    # BM25 candidates come first; the shortfall is filled from the corpus
    assert {"d4", "d5"} <= set(a[0].negative_ids)


def test_training_groups_exclude_eval_queries(tiny: BeirDataset) -> None:
    tiny.qrels["train"]["q4"] = {"d2": 1}  # leak a test query into train
    try:
        groups = build_training_groups(tiny, {}, negatives_per_query=1)
        assert "q4" not in {g.qid for g in groups}
    finally:
        del tiny.qrels["train"]["q4"]
