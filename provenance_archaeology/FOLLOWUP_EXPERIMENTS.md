# Prioritized Follow-Up Experiments & Validation Roadmap

Following Section 9, no additional models were trained during this passive/intervention archaeology pass. Below is a prioritized roadmap of follow-up experiments, distinguishing **zero-training analytical extensions**, **human/collaborator validations**, and **controlled re-training / replica experiments** (with expected scientific value and computational cost).

---

## Priority 1 — Zero-Training Mechanistic Follow-Ups (CPU/Single-GPU, < 10 min)

1. **Query-Side vs. Key-Side Factorial Descriptor Swaps (`ANOM-06`):**
   - *Goal:* Close the gap between `replication_1228` Phase B5 (`Q`-patch accounts for `92.6%` of `L1H0` compensation) and Phase B4 (`X`-only `k0×k127` swap moved `d=1` by only `+0.43 pp`).
   - *Protocol:* Perform paired descriptor swaps at the **query position `Y`** (after `L0H0` ablation) and jointly at `(X, Y)` for `{k=0, k=1, k=48, k=127}`—specifically including **`dim 48`**, which Track B/D newly identified as the #2 punctuation-impact descriptor dimension (`dPunct = +0.0330`, `45.6%` pre-punct rate).
   - *Compute:* `< 2` minutes on single CPU/GPU.

2. **`L1H1` Content-Token Split-Key Circuit Dissection (`ANOM-04`):**
   - *Goal:* Determine why `L1H1` has the highest previous-token shifted-key energy (`68.3%` in `:64`) of any head in Daughter despite negative punctuation Shapley.
   - *Protocol:* Disable split-key shifting in `L1H1` alone across content bigrams, non-repeating poetic clauses, and multi-token idioms; inspect top QK-matched token pairs in `L1H1`'s `:64` subspace.
   - *Compute:* `< 5` minutes on single CPU/GPU.

3. **Full-Vocabulary Counterfactual Rhyming & Meter Intervention:**
   - *Goal:* Track B showed Block 2 phonology (`96..126`) has `2.8×–3.9×` higher NLL impact at line-final positions (`+0.113` vs `+0.045`) yet only `+0.30 pp` shift in consecutive-line rhyme mass.
   - *Protocol:* Swap the 19-dim rhyme subvector (`96..114`) of line-1's final character while holding its semantic block (`0..95`) and `input.word` fixed, and measure whether Daughter's line-2 final prediction shifts toward the swapped rhyme group (`causal rhyme steering`) vs. solely using Block 2 to disambiguate the `99` semantic twins.
   - *Compute:* `< 5` minutes on single CPU/GPU.

---

## Priority 2 — Independent Human Linguist & Collaborator Validation

4. **Independent Fluent Chinese Linguist Review of `[REVIEW]` Descriptor Dimensions (`ANOM-01`, `ANOM-02`):**
   - *Targets:* Dimensions `44` (`債` inside warmth/joy/wine), `46`, `48` (`來月花聲歌忘名候衣答音枝點盈雨暖梨白星返藍橋`), `83`, `84`, `88/89` (`貓` inside animate-kinship + domestic), and `94` (`我你愛月花夢兒歌春妳`), plus completion of `analysis-of-daughter/audit/blinded_chinese_review.xlsx`.
   - *Expected value:* Separates ordinary Classical/Vernacular Chinese poetic associations from genuinely EIM-1-idiosyncratic ontology choices.

5. **Collaborator Data Exchange with Jianing (`ANOM-05`):**
   - *Targets:* Import Jianing's `96` archived 64-char sequences (`48/48`) and `20` matched quadruplets (`EIM-1 / Daughter / Tang / Modern`) via `analysis-of-daughter/experiments/replication_1228/protocol/import_collaborator_data.py` to separate `<unk>` density from poetic rhythm/style in OOD self-repair attenuation.

---

## Priority 3 — Controlled Training & Architecture-Matched Replica Experiments (Requires Training)

6. **Controlled 2×2 Factored-Descriptor Ablation Re-Training (Architecture-Matched Replicas):**
   - *Motivation:* Inference-time removal of `descriptors` (`ΔNLL = +1.033`) measures reliance *given* a model trained with descriptors—not how well a 491k-parameter model can perform if trained *without* them from scratch.
   - *Design:* Train `5` seeded architecture-matched replicas (`638,976` floats, 400 steps, `batch=8`, `dropout=0.03`, `AdamW` with matched effective decay `lr×wd ≈ 2.3e-4`) on a `~163 KB` public Traditional Chinese poetry corpus under 4 initialization regimes:
     1. **Full Daughter descriptors** (exact `96` semantic + `32` phonology frozen),
     2. **Random orthogonal frozen descriptors** (same norms `2.0 / 0.5`, destroyed linguistic semantics),
     3. **No descriptors** (`word` embeddings only, matched trainable capacity),
     4. **Semantic-only vs. Phonology-only** frozen descriptors.
   - *Checkpointing:* Save checkpoints every `25` steps (`step 0, 25, 50, ..., 400`) to directly observe: (a) when `L0H0 → L1H0` QK self-repair emerges, (b) whether `word` twin-repulsion (`cos < 0`) is a universal consequence of factored embeddings, (c) how much low-data sample efficiency at `163 KB` is causally attributable to the handcrafted descriptor table, and (d) whether the `bit 0 = 47.6%` AdamW fingerprint and Marchenko-Pastur spike hierarchy emerge identically.
   - *Computational requirements:* Extremely lightweight — 400 steps × batch 8 × 128 ctx on a 491k-parameter model takes **< 30 seconds per run on a single consumer GPU** (`< 15` minutes total for `4 regimes × 5 seeds = 20 runs`, ~500 MB checkpoint disk space).

7. **Dropout & Split-Key Causal Emergence Sweep:**
   - *Design:* Vary `dropout ∈ {0.0, 0.03, 0.10}` across `5` seeds (with step-by-step checkpoints) to test whether `L0H0 → L1H0` QK backup requires `dropout = 0.03` or arises naturally from shared `position.0` architectural redundancy.
   - *Computational requirements:* `15` runs × `< 30` seconds = `< 8` minutes on a single consumer GPU.
