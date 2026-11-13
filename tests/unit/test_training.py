"""Training groups, batches, loss and a short LoRA run on a tiny random Qwen3 (CPU)."""

import json
import math
from pathlib import Path

import pytest
import yaml

from docsearch.reranking import RelevancePrompt
from docsearch.training import GroupCollator, group_size, read_groups

ROOT = Path(__file__).resolve().parents[2]
PROMPT = RelevancePrompt("query {query} document {document}", max_doc_tokens=8)
GROUPS = [
    {"query": "what are index funds", "positive": "index funds", "negatives": ["bond", "the"]},
    {"query": "bond rates", "positive": "bond rates rise", "negatives": ["index funds", "market"]},
    {"query": "the market", "positive": "the market fall", "negatives": ["bond rates", "index"]},
    {"query": "rates rise", "positive": "rates rise and fall", "negatives": ["funds", "the"]},
]


def test_read_groups_and_group_size(tmp_path: Path) -> None:
    path = tmp_path / "groups.jsonl"
    path.write_text("".join(json.dumps(g) + "\n" for g in GROUPS))
    assert read_groups(path) == GROUPS
    assert read_groups(path, limit=1) == GROUPS[:1]
    assert group_size(GROUPS) == 3
    with pytest.raises(ValueError, match="different sizes"):
        group_size([GROUPS[0], {**GROUPS[1], "negatives": ["market"]}])


def test_group_softmax_loss_by_hand() -> None:
    torch = pytest.importorskip("torch")
    from docsearch.training import group_softmax_loss

    scores = [[2.0, 0.0, -1.0], [0.5, 1.5, 0.0]]
    by_hand = sum(math.log(sum(math.exp(s) for s in g)) - g[0] for g in scores) / len(scores)
    loss = group_softmax_loss(torch.tensor(scores).flatten(), group_size=3)
    assert loss.item() == pytest.approx(by_hand)


def test_collator_rows_padding_and_positions(tiny_tokenizer) -> None:
    torch = pytest.importorskip("torch")
    batch = GroupCollator(tiny_tokenizer, PROMPT)(GROUPS[:2])
    mask, pos = batch["attention_mask"], batch["position_ids"]
    assert batch["input_ids"].shape[0] == 2 * 3  # groups x (positive + negatives)
    assert (mask[:, -1] == 1).all()  # left padding: every row ends on its last real token
    first_real = mask.argmax(-1)
    assert (pos[torch.arange(len(pos)), first_real] == 0).all()
    assert (pos[:, -1] == mask.sum(-1) - 1).all()
    row0 = tiny_tokenizer.decode(batch["input_ids"][0][mask[0].bool()])
    assert "document index funds" in row0  # the first group's positive comes first


def test_lora_training_lowers_loss_and_saved_adapter_reloads(
    tmp_path: Path, tiny_qwen3, tiny_tokenizer
) -> None:
    pytest.importorskip("peft")
    from docsearch.reranking import YesNoReranker, load_model
    from docsearch.training.trainer import RerankerTrainer, build_model, training_arguments

    base = tmp_path / "base"
    tiny_qwen3.save_pretrained(base)
    tiny_tokenizer.save_pretrained(base)
    cfg = yaml.safe_load((ROOT / "configs/training/qlora.yaml").read_text())
    cfg["method"] = "lora"  # 4-bit needs a GPU
    cfg["optim"].update(
        optimizer="adamw_torch",
        learning_rate=1e-2,
        warmup_ratio=0.0,
        per_device_batch_size=2,
        gradient_accumulation_steps=1,
        gradient_checkpointing=False,
    )
    cfg["logging"].update(logging_steps=1)
    model, tok = build_model({"hf_model_id": str(base)}, cfg)
    yes_id, no_id = PROMPT.answer_ids(tok)
    trainer = RerankerTrainer(
        model=model,
        args=training_arguments(cfg, tmp_path / "out", seed=0, max_steps=30),
        train_dataset=GROUPS,
        data_collator=GroupCollator(tok, PROMPT),
        processing_class=tok,
        yes_id=yes_id,
        no_id=no_id,
        group_size=group_size(GROUPS),
    )
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5

    adapter = tmp_path / "adapter"
    trainer.save_model(str(adapter))
    docs = ["index funds", "bond rates rise", "the market"]
    trained = YesNoReranker(model.eval(), tok, PROMPT).score("what are index funds", docs)
    reloaded, tok2 = load_model(str(base), adapter=str(adapter), attn_implementation=None)
    again = YesNoReranker(reloaded, tok2, PROMPT).score("what are index funds", docs)
    assert again == pytest.approx(trained, abs=1e-4)  # as scripts/rerank.py loads it
