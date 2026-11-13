import math

import pytest

from docsearch.data import BeirDataset
from docsearch.retrieval import NativeBM25, read_trec_run, top_k, write_trec_run
from docsearch.retrieval.analyzer import analyze


def test_analyzer_stems_and_drops_stopwords() -> None:
    assert analyze("The bonds' prices are FALLING in John's funds") == [
        "bond",
        "price",
        "fall",
        "john",
        "fund",
    ]


@pytest.fixture(scope="module")
def index(tiny: BeirDataset) -> NativeBM25:
    return NativeBM25.build((d.doc_id, d.contents) for d in tiny.corpus.values())


def test_bm25_ranks_relevant_first(tiny: BeirDataset, index: NativeBM25) -> None:
    run = index.search(tiny.queries, k=3)
    best = {q: ranked[0] for q, ranked in top_k(run, 1).items()}
    assert best == {"q1": "d1", "q2": "d6", "q3": "d3", "q4": "d2"}


def test_bm25_matches_lucene_formula(tiny: BeirDataset, index: NativeBM25) -> None:
    # single-term query "roth": only d2 contains it, tf=1
    n, df = len(index.doc_ids), 1
    dl = len(analyze(tiny.corpus["d2"].contents))
    lengths = [len(analyze(d.contents)) for d in tiny.corpus.values()]
    avgdl = sum(lengths) / len(lengths)
    idf = math.log1p((n - df + 0.5) / (df + 0.5))
    expected = idf * 1 / (1 + 0.9 * (1 - 0.4 + 0.4 * dl / avgdl))
    score = index.search({"q": "roth"}, k=1)["q"]["d2"]
    assert score == pytest.approx(expected, rel=1e-5)


def test_index_roundtrip(tmp_path, tiny: BeirDataset, index: NativeBM25) -> None:
    index.save(tmp_path / "idx")
    loaded = NativeBM25.load(tmp_path / "idx")
    assert loaded.search(tiny.queries, k=3) == index.search(tiny.queries, k=3)


def test_trec_roundtrip(tmp_path) -> None:
    run = {"q1": {"d1": 2.0, "d2": 3.5}, "q2": {"d3": 1.0}}
    write_trec_run(run, tmp_path / "r.trec", tag="t")
    lines = (tmp_path / "r.trec").read_text().splitlines()
    assert lines[0] == "q1 Q0 d2 1 3.500000 t"
    assert read_trec_run(tmp_path / "r.trec") == run
