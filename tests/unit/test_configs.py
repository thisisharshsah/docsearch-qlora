from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def test_package_imports() -> None:
    import docsearch  # noqa: F401


@pytest.mark.parametrize(
    ("path", "keys"),
    [
        ("datasets/fiqa.yaml", {"name", "paths", "bm25", "metrics"}),
        ("models/qwen3_1.7b.yaml", {"name", "hf_model_id", "inference"}),
        ("training/qlora.yaml", {"method", "quantization", "lora", "optim", "logging"}),
        ("benchmark/latency.yaml", {"name", "engines", "precisions", "batch_sizes", "output"}),
    ],
)
def test_config_has_required_keys(path: str, keys: set[str]) -> None:
    cfg = yaml.safe_load((CONFIGS / path).read_text())
    assert isinstance(cfg, dict)
    assert keys <= cfg.keys()
