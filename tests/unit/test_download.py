import zipfile

import pytest

from docsearch.data.download import ChecksumError, extract_beir_zip, prepare, sha256


def _make_zip(tmp_path):
    src = tmp_path / "src" / "toy"
    (src / "qrels").mkdir(parents=True)
    (src / "corpus.jsonl").write_text('{"_id": "d1", "title": "", "text": "x"}\n')
    (src / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n")
    archive = tmp_path / "data" / "toy.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as z:
        for p in src.rglob("*"):
            z.write(p, p.relative_to(src.parent))
    return archive, src


def test_extract_flattens_top_folder(tmp_path) -> None:
    archive, _ = _make_zip(tmp_path)
    raw = extract_beir_zip(archive, tmp_path / "raw" / "toy")
    assert (raw / "corpus.jsonl").exists() and (raw / "qrels" / "test.tsv").exists()


def test_prepare_verifies_without_network(tmp_path) -> None:
    archive, src = _make_zip(tmp_path)
    cfg = {
        "name": "toy",
        "paths": {"raw": str(tmp_path / "raw" / "toy")},
        "download": {
            "url": "http://invalid.example/toy.zip",  # never fetched: the archive exists
            "sha256": sha256(archive),
            "files": {"corpus.jsonl": sha256(src / "corpus.jsonl")},
        },
    }
    raw = prepare(cfg, archive_dir=archive.parent)
    assert (raw / "corpus.jsonl").exists()
    assert prepare(cfg, archive_dir=archive.parent) == raw  # second call is a no-op


def test_prepare_rejects_tampered_archive(tmp_path) -> None:
    archive, _ = _make_zip(tmp_path)
    cfg = {
        "name": "toy",
        "paths": {"raw": str(tmp_path / "raw" / "toy")},
        "download": {"url": "http://invalid.example/toy.zip", "sha256": "0" * 64},
    }
    with pytest.raises(ChecksumError):
        prepare(cfg, archive_dir=archive.parent)
