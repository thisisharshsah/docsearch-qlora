from pathlib import Path

import pytest

from docsearch.data import BeirDataset, load_beir

FIXTURES = Path(__file__).parent / "fixtures"
WORDS = "yes no query document what are index funds bond rates rise fall the market".split()
CHAT = (
    "{% for m in messages %}<{{ m.role }}> {{ m.content }} </{{ m.role }}> {% endfor %}"
    "{% if add_generation_prompt %}<assistant> {% endif %}"
)


@pytest.fixture(scope="session")
def tiny() -> BeirDataset:
    return load_beir(FIXTURES / "tiny_beir")


@pytest.fixture(scope="session")
def tiny_tokenizer():
    """Word-level tokenizer over WORDS with a minimal chat template."""
    transformers = pytest.importorskip("transformers")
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
    return tok


@pytest.fixture
def tiny_qwen3(tiny_tokenizer):
    """A fresh two-layer random Qwen3 over the tiny vocabulary, in eval mode."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=len(tiny_tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
    )
    return transformers.Qwen3ForCausalLM(cfg).eval()
