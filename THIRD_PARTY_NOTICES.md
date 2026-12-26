# Third-Party Notices & Provenance

This repository contains only original analysis code, original documentation, original visualizations, and derived experimental metrics/JSON outputs. No third-party model weights, third-party HTML samplers, third-party PyTorch ports, or third-party poetry corpora are redistributed in git.

## 1. OpenAI EIM-1 "Daughter" Poetry Sampler (Fetched On Demand)

- **Source URL:** `https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html`
- **Reference Report:** OpenAI, *Surprising agent behavior in EIM-1* (`https://openai.com/index/surprising-agent-behavior-in-eim1/`)
- **Cryptographic Integrity:** SHA-256 `b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982` (`3,436,677` bytes; `638,976` embedded `float32` tensor values = `2,555,904` raw weight bytes).
- **Redistribution Policy:** Because the public webpage does not carry an explicit open-source license, neither the HTML page nor its unpacked weights are committed to this repository. Running `./reproduce.sh --fetch` downloads the HTML directly from OpenAI's public URL, verifies its SHA-256 hash, and unpacks `checkpoint/model.safetensors` and `checkpoint/config.json` locally (both `.gitignore`d).
- **Independent Reference Implementations:** Both `src/daughter.py` (PyTorch) and `src/daughter_js_ref.mjs` (Node.js `Float64Array`) are clean-room implementations authored independently from the mathematical specification in `PAPER_I_REPORT.md` Section 2.3 and verified to match the live sampler's weights and forward pass (`max diff = 7.11e-15`). We acknowledge the community HuggingFace checkpoint `Sauers/daughter-eim1` as the initial discovery point that motivated independent primary-source extraction; none of its files are redistributed here.

## 2. External Chinese Poetry Corpus (`chinese-poetry/chinese-poetry`, MIT License)

- **Repository:** `https://github.com/chinese-poetry/chinese-poetry`
- **Pinned Commit:** `b8594f81a89752241442f2ce267d6f66f96704ee`
- **License:** MIT License (Copyright (c) 2016 JackeyGao, `https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/b8594f81a89752241442f2ce267d6f66f96704ee/LICENSE`)
- **Redistribution Policy:** Raw corpus JSON files are excluded from git via `.gitignore` and fetched on demand from the pinned commit above with per-file SHA-256 verification via `src/fetch_assets.py`.

## 3. Model-Generated Evaluation Fixture (`results/heldout_poems_1000.json`)

- `results/heldout_poems_1000.json` stores `1,000` 48-token integer ID sequences (`T = 48`) sampled from Daughter at fixed seeds (`10000..10999`) to guarantee device-independent reproducibility of downstream analyses across CPU and GPU hosts. Because Daughter is a character-level model trained on Chinese poetry, users should note that generated excerpts may reflect patterns from its underlying 163 KB training corpus.
