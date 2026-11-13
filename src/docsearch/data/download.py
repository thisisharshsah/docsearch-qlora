"""Download a BEIR dataset zip, verify its checksums and extract it to ``paths.raw``.

Datasets are not committed to git; this makes every copy of ``data/raw`` byte-identical.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path


class ChecksumError(RuntimeError):
    pass


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(path: str | Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ChecksumError(f"{path}: sha256 {actual} != expected {expected}")


def verify_files(root: str | Path, files: Mapping[str, str]) -> None:
    for rel, expected in files.items():
        verify(Path(root) / rel, expected)


def fetch(url: str, dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)
    return dest


def extract_beir_zip(archive: str | Path, raw_dir: str | Path) -> Path:
    """Unzip into ``raw_dir``; BEIR zips hold one top-level folder, which is flattened away."""
    raw_dir = Path(raw_dir)
    with tempfile.TemporaryDirectory(dir=raw_dir.parent if raw_dir.parent.exists() else None) as t:
        with zipfile.ZipFile(archive) as z:
            z.extractall(t)
        entries = [p for p in Path(t).iterdir() if not p.name.startswith("__MACOSX")]
        src = entries[0] if len(entries) == 1 and entries[0].is_dir() else Path(t)
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        raw_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), raw_dir)
    return raw_dir


def prepare(cfg: Mapping, *, force: bool = False, archive_dir: str | Path = "data") -> Path:
    """Make ``cfg['paths']['raw']`` hold the verified dataset, downloading only if needed."""
    dl, raw = cfg["download"], Path(cfg["paths"]["raw"])
    if not force and raw.exists():
        try:
            verify_files(raw, dl.get("files", {}))
            return raw
        except (ChecksumError, FileNotFoundError):
            pass
    archive = Path(archive_dir) / f"{cfg['name']}.zip"
    if force or not archive.exists():
        fetch(dl["url"], archive)
    verify(archive, dl["sha256"])
    extract_beir_zip(archive, raw)
    verify_files(raw, dl.get("files", {}))
    return raw
