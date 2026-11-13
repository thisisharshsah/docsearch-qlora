"""Reranker on a tiny random Qwen3; skipped where torch/transformers aren't installed (CI)."""

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from docsearch.reranking import RelevancePrompt, RerankStats, YesNoReranker  # noqa: E402

WORDS = "yes no query document what are index funds bond rates rise fall the market".split()
CHAT = (
    "{% for m in messages %}<{{ m.role }}> {{ m.content }} </{{ m.role }}> {% endfor %}"
    "{% if add_generation_prompt %}<assistant> {% endif %}"
)


@pytest.fixture(scope="module")
def reranker() -> YesNoReranker:
    from tokenizers import Tokenizer, models, pre_tokenizers

    specials = ["<pad>", "<unk>", "<system>", "</system>", "<user>", "</user>", "<assistant>"]
    vocab = {w: i for i, w in enumerate(specials + WORDS)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", unk_token="<unk>", eos_token="<pad>"
    )
    tok.chat_template = CHAT
    tok.padding_side = "left"
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
    )
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    prompt = RelevancePrompt("query {query} document {document}", max_doc_tokens=8)
    return YesNoReranker(model, tok, prompt, batch_size=2)


def test_scores_are_finite_log_odds_and_batch_invariant(reranker: YesNoReranker) -> None:
    docs = ["index funds", "bond rates rise and fall in the market", "the market", "bond"]
    small = reranker.score("what are index funds", docs)
    reranker.batch_size = 4
    try:
        big = reranker.score("what are index funds", docs)
    finally:
        reranker.batch_size = 2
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
