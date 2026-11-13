import math

import pytest

from docsearch.reranking.prompt import RelevancePrompt, yes_probability

TEMPLATE = "Query: {query}\nDocument: {document}\n"


class WordTokenizer:
    """Whitespace tokenizer with a chat template, enough to test prompt construction."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        inv = {i: w for w, i in self.vocab.items()}
        return " ".join(inv[i] for i in ids)

    def apply_chat_template(self, messages, **kwargs) -> str:
        assert kwargs["add_generation_prompt"] and kwargs["enable_thinking"] is False
        return "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages) + "<a>"


def test_render_and_truncate() -> None:
    tok = WordTokenizer()
    prompt = RelevancePrompt(TEMPLATE, max_query_tokens=2, max_doc_tokens=3)
    text = prompt.render(tok, "what are index funds", "Index funds track the market cheaply")
    assert "<user>Query: what are\nDocument: Index funds track</user>" in text
    assert text.startswith("<system>") and text.endswith("<a>")


def test_answer_ids_single_token() -> None:
    tok = WordTokenizer()
    yes, no = RelevancePrompt(TEMPLATE).answer_ids(tok)
    assert yes != no
    with pytest.raises(ValueError):
        RelevancePrompt(TEMPLATE, positive_token="yes indeed").answer_ids(tok)


@pytest.mark.parametrize(("ly", "ln"), [(2.0, -1.0), (0.0, 0.0), (-3.0, 4.0)])
def test_yes_probability_is_normalized_softmax(ly: float, ln: float) -> None:
    py, pn = math.exp(ly), math.exp(ln)  # unnormalized; the vocabulary sum cancels
    assert yes_probability(ly, ln) == pytest.approx(py / (py + pn))


def test_from_configs_reads_model_and_dataset() -> None:
    p = RelevancePrompt.from_configs(
        {"prompt": {"template": TEMPLATE, "positive_token": "yes", "negative_token": "no"}},
        {"text": {"max_query_tokens": 8, "max_doc_tokens": 16}},
    )
    assert (p.max_query_tokens, p.max_doc_tokens) == (8, 16)
