"""Yes/no relevance prompt and score, shared by training and reranking (T12).

The model reads one (query, document) pair in a chat turn with thinking disabled and is scored on
its next token: P(yes) / (P(yes) + P(no)) = sigmoid(logit_yes - logit_no). Rankings use the
log-odds logit_yes - logit_no, which has the same order but never saturates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query. "
    'Answer only "yes" or "no".'
)


class ChatTokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...
    def decode(self, ids: list[int], skip_special_tokens: bool = ...) -> str: ...
    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str: ...


@dataclass(frozen=True)
class RelevancePrompt:
    template: str
    positive_token: str = "yes"
    negative_token: str = "no"
    max_query_tokens: int = 64
    max_doc_tokens: int = 448

    @classmethod
    def from_configs(cls, model_cfg: dict, data_cfg: dict) -> RelevancePrompt:
        p, t = model_cfg["prompt"], data_cfg.get("text", {})
        return cls(
            template=p["template"],
            positive_token=p.get("positive_token", "yes"),
            negative_token=p.get("negative_token", "no"),
            max_query_tokens=t.get("max_query_tokens", 64),
            max_doc_tokens=t.get("max_doc_tokens", 448),
        )

    def truncate(self, tok: ChatTokenizer, text: str, max_tokens: int) -> str:
        ids = tok.encode(text, add_special_tokens=False)
        return text if len(ids) <= max_tokens else tok.decode(ids[:max_tokens])

    def render(self, tok: ChatTokenizer, query: str, document: str) -> str:
        """Full model input, ending right where the yes/no token is predicted."""
        user = self.template.format(
            query=self.truncate(tok, query, self.max_query_tokens),
            document=self.truncate(tok, document, self.max_doc_tokens),
        ).strip()
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def answer_ids(self, tok: ChatTokenizer) -> tuple[int, int]:
        """Token IDs of the positive and negative answers; each must be a single token."""
        ids = []
        for word in (self.positive_token, self.negative_token):
            enc = tok.encode(word, add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError(f"{word!r} is {len(enc)} tokens; the score needs one token")
            ids.append(enc[0])
        return ids[0], ids[1]


def yes_probability(logit_yes: float, logit_no: float) -> float:
    """P(yes) / (P(yes) + P(no)) from the two next-token logits."""
    return 1.0 / (1.0 + math.exp(logit_no - logit_yes))
