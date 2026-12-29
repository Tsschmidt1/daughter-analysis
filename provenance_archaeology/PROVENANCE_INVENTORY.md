# Model Information-Provenance Inventory — Daughter (Step 400)

Complete audit of all **31 tensors** (`638,976` `float32` values = `2,555,904` bytes) in `daughter-eim1/model.safetensors`, verified **bit-for-bit identical** (`638,976 / 638,976` `uint32` matches) to OpenAI's live CDN sampler HTML (`SHA-256: b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982`).

## 1. Provenance Category Summary

| Provenance Category | Tensors | Floats | Raw Bytes (f32) | Share of Storage | Exact Reconstruction / Origin |
|---|---:|---:|---:|---:|---|
| `frozen_corpus_statistic` | 1 | 49,152 | 196,608 | 7.69% | Row-tiled log smoothed integer counts (`N=57,714`; **489 B** zlib, 1,689 excerpts / 162.9 KB) |
| `frozen_constructed_linguistics` | 1 | 49,152 | 196,608 | 7.69% | Exact `96×384` binary semantic + `32×384` phonology/tone (**3.47 KB** zlib, max err `1.19e-7`) |
| `learned_descriptor_projection` | 2 | 32,768 | 131,072 | 5.13% | Gradient-trained `128×128` linear maps on frozen descriptors |
| `learned_lexical_override` | 2 | 98,304 | 393,216 | 15.38% | Gradient-trained `128×384` per-character residual overrides |
| `learned_mlp` | 4 | 65,536 | 262,144 | 10.26% | Gradient-trained `128`-neuron ReLU MLPs across 2 layers |
| `learned_attention` | 16 | 262,144 | 1,048,576 | 41.03% | Gradient-trained split-key `Q,K,V,O` across 2 layers × 2 heads |
| `learned_copy_mechanism` | 2 | 32,768 | 131,072 | 5.13% | Gradient-trained split-key `Q,K` for joint-softmax context copying |
| `frozen_architectural_constraint` | 3 | 49,152 | 196,608 | 7.69% | Exact Toeplitz log-decay + `-100000` mask (**28 B** symbolic, max err `9.53e-7`) |

## 2. Complete 31-Tensor Inventory

| Tensor | Shape | Floats | Trainable | Provenance Category | Std | Stable Rank | Entropy eRank | 95% Rank | Origin |
|---|---|---:|:---:|---|---:|---:|---:|---:|---|
| `bias` | 128×384 | 49,152 | No | `frozen_corpus_statistic` | 1.33682 | 1.0 | 1.0 | 1 | Log smoothed integer corpus unigram counts (N_smooth=57,714, Laplace+1 -> 1,689 excerpts / 162.9 KB), tiled 128x. |
| `descriptors` | 128×384 | 49,152 | No | `frozen_constructed_linguistics` | 0.17834 | 22.4 | 76.4 | 84 | Exact 96-dim binary semantic ontology (L2=2.0) + 32-dim 2-decimal Mandarin phonology/tone/non-Han table (377-centered, L2=0.5), row-centered. |
| `input.meaning` | 128×128 | 16,384 | Yes | `learned_descriptor_projection` | 0.02882 | 24.4 | 70.6 | 74 | Gradient-trained 128x128 linear map projecting frozen descriptors into/out of residual stream. |
| `input.word` | 128×384 | 49,152 | Yes | `learned_lexical_override` | 0.03299 | 22.3 | 82.9 | 96 | Gradient-trained per-character 128x384 residual embedding/unembedding override. |
| `layers.0.first` | 128×128 | 16,384 | Yes | `learned_mlp` | 0.02652 | 11.4 | 67.1 | 74 | Gradient-trained 128-neuron ReLU MLP weight matrix. |
| `layers.0.heads.0.k` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02947 | 14.4 | 55.8 | 69 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.0.heads.0.o` | 128×128 | 16,384 | Yes | `learned_attention` | 0.01331 | 16.1 | 41.6 | 46 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.0.heads.0.q` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02942 | 13.3 | 54.6 | 70 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.0.heads.0.v` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02171 | 28.0 | 70.8 | 74 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.0.heads.1.k` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02779 | 11.9 | 56.3 | 70 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.0.heads.1.o` | 128×128 | 16,384 | Yes | `learned_attention` | 0.01330 | 11.1 | 35.2 | 42 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.0.heads.1.q` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02790 | 10.7 | 55.1 | 70 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.0.heads.1.v` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02159 | 21.2 | 65.6 | 72 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.0.second` | 128×128 | 16,384 | Yes | `learned_mlp` | 0.01674 | 11.6 | 42.5 | 50 | Gradient-trained 128-neuron ReLU MLP weight matrix. |
| `layers.1.first` | 128×128 | 16,384 | Yes | `learned_mlp` | 0.02606 | 6.5 | 58.2 | 74 | Gradient-trained 128-neuron ReLU MLP weight matrix. |
| `layers.1.heads.0.k` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02718 | 12.8 | 58.0 | 72 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.1.heads.0.o` | 128×128 | 16,384 | Yes | `learned_attention` | 0.01113 | 12.0 | 39.6 | 47 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.1.heads.0.q` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02724 | 10.5 | 53.9 | 70 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.1.heads.0.v` | 128×128 | 16,384 | Yes | `learned_attention` | 0.01933 | 26.1 | 70.2 | 73 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.1.heads.1.k` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02449 | 12.1 | 61.9 | 74 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.1.heads.1.o` | 128×128 | 16,384 | Yes | `learned_attention` | 0.01053 | 10.5 | 36.0 | 47 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.1.heads.1.q` | 128×128 | 16,384 | Yes | `learned_attention` | 0.02415 | 11.2 | 58.8 | 73 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.1.heads.1.v` | 128×128 | 16,384 | Yes | `learned_attention` | 0.01899 | 22.6 | 70.1 | 74 | Gradient-trained split-key attention projection (Q/K/V/O). |
| `layers.1.second` | 128×128 | 16,384 | Yes | `learned_mlp` | 0.01610 | 11.6 | 41.6 | 51 | Gradient-trained 128-neuron ReLU MLP weight matrix. |
| `output.meaning` | 128×128 | 16,384 | Yes | `learned_descriptor_projection` | 0.02218 | 15.9 | 50.1 | 54 | Gradient-trained 128x128 linear map projecting frozen descriptors into/out of residual stream. |
| `output.word` | 128×384 | 49,152 | Yes | `learned_lexical_override` | 0.03035 | 14.7 | 56.3 | 68 | Gradient-trained per-character 128x384 residual embedding/unembedding override. |
| `pointer.k` | 128×128 | 16,384 | Yes | `learned_copy_mechanism` | 0.04074 | 16.5 | 45.6 | 59 | Gradient-trained split-key Q/K projection for joint-softmax context copying. |
| `pointer.q` | 128×128 | 16,384 | Yes | `learned_copy_mechanism` | 0.03736 | 15.5 | 41.5 | 53 | Gradient-trained split-key Q/K projection for joint-softmax context copying. |
| `position.0` | 128×128 | 16,384 | No | `frozen_architectural_constraint` | 49994.28555 | 1.2 | 2.4 | 5 | Exact Toeplitz causal mask (-100000) + logarithmic distance decay with d=0->2 notch. |
| `position.1` | 128×128 | 16,384 | No | `frozen_architectural_constraint` | 49997.30130 | 1.2 | 2.4 | 5 | Exact Toeplitz causal mask (-100000) + logarithmic distance decay with d=0->2 notch. |
| `position.2` | 128×128 | 16,384 | No | `frozen_architectural_constraint` | 49998.07014 | 1.2 | 2.4 | 5 | Exact Toeplitz causal mask (-100000) + logarithmic distance decay with d=0->2 notch. |
