#!/usr/bin/env python3
"""On-demand primary-source asset & pinned external poetry fetcher for Analysis of Daughter.

1. Downloads OpenAI's public Daughter poetry sampler HTML directly from OpenAI's CDN,
   verifies its exact SHA-256 hash, and unpacks checkpoint/model.safetensors and
   checkpoint/config.json bit-for-bit from the embedded base64 Float32Array payload.
2. Downloads all 11 MIT-licensed external Chinese poetry JSON files from an immutable
   pinned commit of chinese-poetry/chinese-poetry with per-file SHA-256 verification.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from paths import ARCHIVE_DIR, DATA_DIR, SEED_DIR

CDN_URL = "https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html"
EXPECTED_CDN_SHA256 = "b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982"
EXPECTED_TOTAL_FLOATS = 638976
EXPECTED_RAW_WEIGHTS_SHA256 = None  # Computed & checked dynamically against CDN HTML payload

# Immutable pinned commit of MIT-licensed https://github.com/chinese-poetry/chinese-poetry
POETRY_COMMIT = "b8594f81a89752241442f2ce267d6f66f96704ee"
POETRY_BASE_URL = f"https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/{POETRY_COMMIT}/"

# (local_filename, repo_relative_path, expected_sha256)
EXTERNAL_POETRY_MANIFEST: list[tuple[str, str, str]] = [
    ("tang300.json", "全唐诗/唐诗三百首.json", "d77a145f7470da2ed2f79515944563c062ffc43fceda07f195a36ead66b7e5c7"),
    ("poet_tang_0.json", "全唐诗/poet.tang.0.json", "4f88f429938082523cdc72a1612bd7a7c3e3f7a33f8192c61ae51340efc3c92d"),
    ("poet_tang_1000.json", "全唐诗/poet.tang.1000.json", "6e703b8d8dcedbd6110f6d48d043665ca2131db2035a5bfcef5e59a19aeb6d75"),
    ("song300.json", "宋词/宋词三百首.json", "ca5d74f7fdb9d5a6acc22a7c8b4395228cad4bb8be53df44c19ba83ab6983b20"),
    ("ci_song_0.json", "宋词/ci.song.0.json", "7761bc5ef50305753ea3dcea9e1ef3164e153e3ee366169e9c5a9a7d85b21b22"),
    ("huajianji_1.json", "五代诗词/huajianji/huajianji-1-juan.json", "d8e29efa6cfa1fc7db9972bec2c645eb0a7788d724c7b6fe5eac6021de5bc694"),
    ("huajianji_2.json", "五代诗词/huajianji/huajianji-2-juan.json", "14e26a139a59b47a9a997859e79831b4e759b5386a96b042b24f31690204925d"),
    ("huajianji_3.json", "五代诗词/huajianji/huajianji-3-juan.json", "bca0f20f1ca510505f438a67527b4928b615aac5e13b9c5ca5622aaa83384e31"),
    ("huajianji_4.json", "五代诗词/huajianji/huajianji-4-juan.json", "22c5c6ad952d13be7c0cb61967798a6cce9a1d4663cd3c3870136d6f0b0ca1d5"),
    ("huajianji_5.json", "五代诗词/huajianji/huajianji-5-juan.json", "f4b8cbe33b40d2fe6f603ef004c2f9621eb7e781ef25673951688f5dbd27ecb9"),
    ("yuanqu.json", "元曲/yuanqu.json", "c2be37d2349cec99ec7f2d7c4107eb08bbb3ac869221db24531c8ffed2a88b12"),
]


def _download_with_retry(url: str, timeout: int = 30, attempts: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "analysis-of-daughter-repro/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt < attempts:
                time.sleep(1.0 * attempt)
    assert last_err is not None
    raise last_err


def ensure_cdn_html(force: bool = False) -> Path:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    html_path = ARCHIVE_DIR / "cdn_sampler_index.html"
    if force or not html_path.exists():
        print(f"Downloading primary-source OpenAI sampler HTML from {CDN_URL} ...")
        raw = _download_with_retry(CDN_URL, timeout=30)
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != EXPECTED_CDN_SHA256:
            raise RuntimeError(
                f"CDN HTML SHA-256 mismatch: got {got_sha}, expected {EXPECTED_CDN_SHA256}"
            )
        html_path.write_bytes(raw)
        print(f"Saved {html_path.name} ({len(raw):,} bytes, SHA-256 verified).")
    else:
        got_sha = hashlib.sha256(html_path.read_bytes()).hexdigest()
        if got_sha != EXPECTED_CDN_SHA256:
            raise RuntimeError(
                f"Cached CDN HTML SHA-256 mismatch: got {got_sha}, expected {EXPECTED_CDN_SHA256}"
            )
    return html_path


def unpack_checkpoint_from_html(html_path: Path, force: bool = False) -> None:
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    st_path = SEED_DIR / "model.safetensors"
    cfg_path = SEED_DIR / "config.json"
    if not force and st_path.exists() and cfg_path.exists():
        return

    text = html_path.read_text(encoding="utf-8", errors="replace")
    m_meta = re.search(r'(\{"page":".*?"weights":\[\[.*?\]\]\})', text)
    if m_meta is None:
        raise RuntimeError("Could not locate embedded metadata JSON in CDN HTML")
    meta = json.loads(m_meta.group(1))

    b64_matches = re.findall(r"[A-Za-z0-9+/=]{1000000,}", text)
    if not b64_matches:
        raise RuntimeError("Could not locate embedded base64 Float32Array payload in CDN HTML")
    w_bytes = base64.b64decode(b64_matches[0])
    if len(w_bytes) != EXPECTED_TOTAL_FLOATS * 4:
        raise RuntimeError(f"Unexpected payload byte length: {len(w_bytes)}")

    tensors: dict[str, torch.Tensor] = {}
    offset = 0
    total = 0
    for name, shape in meta["weights"]:
        numel = int(np.prod(shape))
        arr = np.frombuffer(w_bytes, dtype="<f4", count=numel, offset=offset).reshape(shape).copy()
        offset += numel * 4
        total += numel
        tensors[name] = torch.from_numpy(arr)

    assert total == EXPECTED_TOTAL_FLOATS, f"Expected {EXPECTED_TOTAL_FLOATS} floats, got {total}"
    save_file(tensors, str(st_path), metadata={"source": CDN_URL, "step": "400"})

    cfg_obj = {"config": meta["c"], "vocab": list(meta["page"])}
    cfg_path.write_text(json.dumps(cfg_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Unpacked {len(tensors)} tensors ({total:,} float32 values) to {st_path.name} and {cfg_path.name}.")


def ensure_external_poetry(force: bool = False) -> Path:
    """Download and SHA-256-verify all 11 external Chinese poetry JSON files from pinned commit."""
    ext_dir = DATA_DIR / "external_poetry"
    ext_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for local_name, rel_path, exp_sha in EXTERNAL_POETRY_MANIFEST:
        p = ext_dir / local_name
        if force or not p.exists():
            url = POETRY_BASE_URL + urllib.parse.quote(rel_path)
            raw = _download_with_retry(url, timeout=30)
            got_sha = hashlib.sha256(raw).hexdigest()
            if got_sha != exp_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for {local_name} (pinned commit {POETRY_COMMIT}): "
                    f"got {got_sha}, expected {exp_sha}"
                )
            p.write_bytes(raw)
            fetched += 1
        else:
            got_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if got_sha != exp_sha:
                raise RuntimeError(
                    f"Cached {local_name} SHA-256 mismatch: got {got_sha}, expected {exp_sha}"
                )
    if fetched > 0:
        print(f"Downloaded & SHA-256 verified {fetched} external poetry files (commit {POETRY_COMMIT[:10]}).")
    return ext_dir


def ensure_assets(force: bool = False, include_poetry: bool = True) -> None:
    html_path = ensure_cdn_html(force=force)
    unpack_checkpoint_from_html(html_path, force=force)
    if include_poetry:
        ensure_external_poetry(force=force)


if __name__ == "__main__":
    import sys

    force_flag = "--force" in sys.argv
    no_poetry = "--no-poetry" in sys.argv
    ensure_assets(force=force_flag, include_poetry=not no_poetry)
    print("All primary-source assets (CDN HTML, unpacked checkpoint, pinned external poetry) are ready.")
