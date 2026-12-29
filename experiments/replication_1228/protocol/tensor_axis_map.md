# Daughter Step 400 — Tensor & Axis Intervention Map

Every intervention in this replication package maps directly to concrete tensors and axes in `src/daughter.py` and `experiments/replication_1228/src/common.py`.

> **Critical indexing distinction:**
> - **Descriptor coordinate `k`** (`k ∈ {0, 1, ..., 127}`): row index `0` of `W["descriptors"]` (shape `[128, 384]` = `[128, 384]`, i.e. `[n_descriptors, vocab_size]`). For example, **`k = 1`** is row 1 of `W["descriptors"]` (`descriptors[1, :]`), a fixed character feature coordinate.
> - **Attention distance `d`** (`d = t - j`, `0 ≤ d ≤ t`): relative key offset inside causal attention matrix `A[b, t, j]` (shape `[B, T, T]`). For example, **`d = 1`** is key `j = t - 1` (the immediately preceding position), undefined at `t = 0`.
> These two indices are completely distinct concepts and are never conflated.

## 1. Checkpoint Tensor Shapes (31 tensors, 638,976 float32 values)

| Tensor | Shape | Axis Semantics | Trainable? |
|---|---|---|---|
| `descriptors` | `[128, 384]` | `[k=128, token_id=384]` | Frozen |
| `input.word` | `[128, 384]` | `[d_model=128, token_id=384]` | Trainable |
| `input.meaning` | `[128, 128]` | `[d_model=128, k=128]` | Trainable |
| `output.word` | `[128, 384]` | `[d_model=128, token_id=384]` | Trainable |
| `output.meaning` | `[128, 128]` | `[d_model=128, k=128]` | Trainable |
| `bias` | `[128, 384]` | `[period=128, vocab=384]` (tiled 1D unigram prior) | Frozen |
| `position.0` | `[128, 128]` | `[query_t=128, key_j=128]` (used by H0 in L0 & L1) | Frozen |
| `position.1` | `[128, 128]` | `[query_t=128, key_j=128]` (used by H1 in L0 & L1) | Frozen |
| `position.2` | `[128, 128]` | `[query_t=128, key_j=128]` (used by Pointer) | Frozen |
| `layers.{0,1}.heads.{0,1}.{q,k,v,o}` | `[128, 128]` | `[out_dim=128, in_dim=128]` (full-width single-head projections) | Trainable |
| `layers.{0,1}.first` | `[128, 128]` | `[d_ff=128, d_model=128]` (ReLU hidden size = 128) | Trainable |
| `layers.{0,1}.second` | `[128, 128]` | `[d_model=128, d_ff=128]` | Trainable |
| `pointer.{q,k}` | `[128, 128]` | `[d_model=128, d_model=128]` | Trainable |

*(Note: `layers.l.first` has shape `[128, 128]` in the actual Step 400 weights — i.e., 128 ReLU neurons per layer, matching `README.md`.)*

## 2. Exact Forward Equations & Intervention Locations

1. **Factored Embeddings & Descriptor Projection** (`src/daughter.py` L39–40; `common.py` `build_modified_embeddings`):
   - `embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T` → shape `[384, 128]`.
   - `unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T` → shape `[384, 128]`.
   - Input descriptor ablation of dimension(s) `S`: zero rows `D_in[S, :] = 0` in a cloned copy of `W["descriptors"]` before computing `W["input.meaning"] @ D_in`. Leaves `output` path untouched unless output ablation is also requested.
   - Output descriptor ablation of dimension(s) `S`: zero rows `D_out[S, :] = 0` in a cloned copy before computing `W["output.meaning"] @ D_out`. On fixed teacher-forced inputs, output-only descriptor edits cannot alter any hidden state, RMSNorm denominator, or attention matrix (`A10`), only `vocab_logits`.
   - Local position-only descriptor swap at position `p` (Phase B): replaces only `x[:, p, :]` with `in_word[id_p] + (W["input.meaning"] @ D_swapped_col)` while keeping `ids` (and thus Pointer copy scatter labels), position indices, `input.word`, and all other positions unchanged.

2. **Pre-RMSNorm Denominators** (`src/daughter.py` L19–21, L95, L106, L112; `common.py` `DaughterEngine._rms`):
   - `r(x) = sqrt(mean(x^2, dim=-1, keepdim=True) + 1e-6)` → shape `[B, T, 1]`.
   - Five denominators in causal order: `L0_attn`, `L0_mlp`, `L1_attn`, `L1_mlp`, `final`.
   - **All-RMSNorm-Frozen control**: supplies clean `r_clean` for all 5 denominators while retaining the current perturbed numerators `x` at every step.

3. **Split-Key Shifting & Positional Mask** (`src/daughter.py` L56–76; `common.py` `_split_key_parts`):
   - For any head `name` (`layers.l.heads.i` or `pointer`) with `width = 128`, `half = 64`:
     - `q = h @ W[name + ".q"].T` → `[B, T, 128]`
     - `k_raw = h @ W[name + ".k"].T` → `[B, T, 128]`
     - `k_shifted[:, 0, :64] = 0`, `k_shifted[:, j, :64] = k_raw[:, j-1, :64]` (`j >= 1`), and `k_shifted[:, j, 64:] = k_raw[:, j, 64:]`.
     - Thus key `j` encodes `(token_{j-1} [:64], token_j [64:])`, and at `j = t - 1` (`d = 1`) it carries `k_raw` from `t - 2` in its first half and `k_raw` from `t - 1` in its second half; meanwhile key `j = t` (`d = 0`) carries `k_raw` from `t - 1` in its first half!
   - `scores = (q @ k_shifted.transpose(1, 2)) / sqrt(128) + W[f"position.{index}"][:T, :T]`
   - Causal lower-triangular mask (`j <= t`); entries `j > t` set to `-inf`.

4. **Residual Writes & Head/MLP Ablation** (`src/daughter.py` L97–110; `common.py` `DaughterEngine.forward`):
   - Head additive contribution: `ho = (A @ (h @ W[n+".v"].T)) @ W[n+".o"].T` → `[B, T, 128]`.
   - Added to residual stream: `x = x + ho_0 + ho_1`.
   - **Zero ablation**: sets `ho = 0` (head additive write only, before residual addition).
   - **Position-matched mean ablation**: replaces `ho` with padding-masked position-matched mean `[1, T, 128]` computed from clean reference activations before residual addition.
   - **L1H0 Clamping under L0H0 perturbation**:
     - Clean output clamp (`A+V`): replaces `ho_L1H0` with `ho_L1H0_clean`.
     - Clean attention clamp (`A-clamp`): uses `A10_clean` with current `V10 = h1 @ W_v^T`.
     - Clean value clamp (`V-clamp`): uses current `A10` with `V10_clean`.
     - Other heads (`L0H1`, `L1H1`), MLPs (`L0MLP`, `L1MLP`), and `Pointer` remain live unless explicitly specified.

5. **Joint Vocabulary + Pointer Softmax & Copy Scatter** (`src/daughter.py` L113–126; `common.py` `DaughterEngine.forward`):
   - `vocab_logits = x_final @ unembed.T + W["bias"][:T]` → `[B, T, 384]`
   - `ptr_logits = _split_key_parts(x_final, "pointer", 2)` → `[B, T, T]`
   - `both = softmax(cat([vocab_logits, ptr_logits], dim=-1), dim=-1)` → `[B, T, 384 + T]`
   - `p_vocab = both[..., :384]`, `p_copy = both[..., 384:]`
   - `copied = scatter_add(zeros, dim=2, index=ids[:, None, :].expand(B, T, T), src=p_copy)` (aggregates repeated context occurrences onto each vocabulary token ID)
   - `probs = p_vocab + copied` (exact sum = 1.0 over 384 vocabulary tokens; NLL = `-log(probs[b, t, target])` in natural log units).
   - **Pointer-off** (in 128-coalition zero screens): sets `ptr_logits = -inf` (so `p_copy = 0` and softmax normalizes purely over the 384 vocabulary logits).
   - **Pointer-mean** (in 128-coalition symmetric mean screens): replaces `ptr_logits` with the position-matched causal mean `ptr_mean_oos[:T, :T]` computed on clean reference sequences (with strict upper triangle `-inf`). In asymmetric mean screens (`mean_ptr_off`), Pointer is disabled (`-inf`) while the 6 residual components use their reference mean.
