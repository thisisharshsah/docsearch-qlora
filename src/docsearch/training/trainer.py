"""LoRA / QLoRA fine-tuning of a causal LM as a yes/no reranker (T13, T15).

``method: qlora`` loads the base in 4-bit NF4 (bitsandbytes) and trains a LoRA adapter on top
(Dettmers et al., 2023); ``method: lora`` keeps the base in bf16. Everything else comes from the
same training config, so the two runs differ only in the base precision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import Trainer, TrainingArguments

from docsearch.training.loss import group_softmax_loss

METHODS = ("lora", "qlora")


def build_model(model_cfg: dict, train_cfg: dict):
    """Return (peft_model, tokenizer) ready for training."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    method = train_cfg["method"]
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    optim = train_cfg["optim"]
    use_bf16 = bool(optim.get("bf16", True)) and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    gradient_checkpointing = bool(optim.get("gradient_checkpointing", True))

    revision = model_cfg.get("revision", "main")
    kwargs: dict[str, Any] = {"revision": revision, "dtype": dtype}
    if model_cfg.get("attn_implementation"):
        kwargs["attn_implementation"] = model_cfg["attn_implementation"]
    if method == "qlora":
        q = train_cfg["quantization"]
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=q.get("load_in_4bit", True),
            bnb_4bit_quant_type=q.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=q.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_compute_dtype=getattr(torch, q.get("bnb_4bit_compute_dtype", "bfloat16")),
        )
        kwargs["device_map"] = {"": 0 if torch.cuda.is_available() else "cpu"}

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["hf_model_id"], revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_model_id"], **kwargs)
    model.config.use_cache = False
    if method == "qlora":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

    lora = train_cfg["lora"]
    peft_cfg = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        bias=lora.get("bias", "none"),
        target_modules=lora["target_modules"],
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, peft_cfg), tokenizer


def training_arguments(
    train_cfg: dict, output_dir: str | Path, seed: int, *, max_steps: int | None = None
) -> TrainingArguments:
    """Map the training config onto ``TrainingArguments``; evaluation runs after training."""
    optim, log = train_cfg["optim"], train_cfg["logging"]
    args: dict[str, Any] = {
        "output_dir": str(output_dir),
        "seed": seed,
        "data_seed": seed,
        "per_device_train_batch_size": optim["per_device_batch_size"],
        "gradient_accumulation_steps": optim["gradient_accumulation_steps"],
        "learning_rate": optim["learning_rate"],
        "weight_decay": optim["weight_decay"],
        "warmup_steps": optim["warmup_ratio"],  # transformers 5: a float below 1 is a ratio
        "lr_scheduler_type": optim["lr_scheduler"],
        "num_train_epochs": optim["epochs"],
        "max_grad_norm": optim["max_grad_norm"],
        "optim": optim["optimizer"],
        "gradient_checkpointing": bool(optim.get("gradient_checkpointing", True)),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": bool(optim.get("bf16", True)) and torch.cuda.is_available(),
        "logging_steps": log["logging_steps"],
        "save_strategy": "steps",
        "save_steps": log["save_steps"],
        "save_total_limit": log.get("save_total_limit", 2),
        "report_to": log.get("report_to", "none"),
        "eval_strategy": "no",
        "remove_unused_columns": False,  # the collator's keys are the model inputs
        "label_names": [],
    }
    if max_steps:
        args["max_steps"] = max_steps
    return TrainingArguments(**args)


class RerankerTrainer(Trainer):
    """``Trainer`` with the group-softmax loss over log-odds of "yes" at the last position."""

    def __init__(self, *args: Any, yes_id: int, no_id: int, group_size: int, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.yes_id, self.no_id, self.group_size = yes_id, no_id, group_size

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            position_ids=inputs["position_ids"],
            logits_to_keep=1,
            use_cache=False,
        )
        logits = out.logits[:, -1, :].float()
        scores = logits[:, self.yes_id] - logits[:, self.no_id]
        loss = group_softmax_loss(scores, self.group_size)
        return (loss, {"scores": scores}) if return_outputs else loss


def peak_memory_gb() -> dict[str, float | None]:
    if not torch.cuda.is_available():
        return {"peak_gpu_mem_gb": None, "peak_gpu_reserved_gb": None}
    gib = 2**30
    return {
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / gib, 2),
        "peak_gpu_reserved_gb": round(torch.cuda.max_memory_reserved() / gib, 2),
    }
