# Catalog of Experimentally Supported Semantic & Cultural Relationships

Every relationship below is classified on the **0–6 Evidence Scale** (Section 10) and attributed to its primary mechanistic source (**Frozen Descriptors**, **Learned Word Overrides**, **Attention**, **MLP**, or **Pointer Copy**).

## 1. Documented EIM-1 Bigrams vs. Classical Chinese Controls (`P(Y | ~X)`)

Across `24` documented EIM-1 bigrams (`15/24` BH-FDR $q < 0.05$, mean excess lift `+3.623` nats) vs. `20` ordinary classical Chinese poetry controls (`13/20` $q < 0.05$, mean excess lift `+3.553` nats), there is **no statistically significant excess advantage for EIM-1 bigrams over classical collocations** (Mann-Whitney $U = 234.0$, $p = 0.897$). Mechanistically, strong collocations depend synergistically on **both frozen descriptors and learned word overrides** (collapsing under either ablation) via the feed-forward MLP pathway (often *strengthening* when attention is removed).

| Suite | Bigram | Intact P | Rank | Excess Lift | BH-FDR q | Gen1000 Obs/Exp | No Desc | No Word | No Attn | No MLP | Evidence Level | Note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `class` | **明月** | 0.2788 | 2 | +5.37 | 0.0213 | 22/2.4 | 0.0147 | 0.2092 | 0.0963 | 0.3099 | Sig (q<0.05) | Ordinary classical: bright moon |
| `class` | **紅葉** | 0.1184 | 2 | +5.09 | 0.0073 | 3/0.0 | 0.0021 | 0.0240 | 0.0112 | 0.0921 | Sig (q<0.05) | Ordinary classical: red leaves |
| `class` | **花落** | 0.1249 | 2 | +4.76 | 0.0073 | 29/0.8 | 0.0034 | 0.0225 | 0.0647 | 0.0905 | Sig (q<0.05) | Ordinary classical: blossoms fall |
| `class` | **聲音** | 0.0636 | 3 | +4.68 | 0.0073 | 84/1.9 | 0.0034 | 0.0243 | 0.0643 | 0.1723 | Sig (q<0.05) | Ordinary classical: sound/voice |
| `class` | **春風** | 0.0976 | 2 | +4.50 | 0.0073 | 8/0.4 | 0.0042 | 0.0191 | 0.0926 | 0.0941 | Sig (q<0.05) | Ordinary classical: spring wind |
| `class` | **秋風** | 0.1097 | 1 | +4.49 | 0.0073 | 4/0.1 | 0.0037 | 0.0377 | 0.0462 | 0.1112 | Sig (q<0.05) | Ordinary classical: autumn wind |
| `class` | **星光** | 0.0326 | 5 | +4.24 | 0.0123 | 0/0.0 | 0.0009 | 0.0034 | 0.0073 | 0.0364 | Sig (q<0.05) | Ordinary classical: starlight |
| `class` | **白雪** | 0.0121 | 17 | +3.96 | 0.0550 | 0/0.0 | 0.0005 | 0.0118 | 0.0053 | 0.0075 | NS | Ordinary classical: white snow |
| `class` | **燈火** | 0.0053 | 34 | +3.74 | 0.0168 | 0/0.0 | 0.0002 | 0.0021 | 0.0037 | 0.0015 | Sig (q<0.05) | Ordinary classical: lamplight |
| `class` | **白雲** | 0.0055 | 34 | +3.65 | 0.0690 | 0/0.0 | 0.0002 | 0.0056 | 0.0055 | 0.0054 | NS | Ordinary classical: white clouds |
| `class` | **夜雨** | 0.0239 | 8 | +3.36 | 0.0316 | 1/0.1 | 0.0034 | 0.0029 | 0.0059 | 0.0164 | Sig (q<0.05) | Ordinary classical: night rain |
| `class` | **春花** | 0.0808 | 3 | +3.29 | 0.0335 | 15/1.1 | 0.0069 | 0.0810 | 0.1383 | 0.0746 | Sig (q<0.05) | Ordinary classical: spring blossom |
| `class` | **歌聲** | 0.0645 | 2 | +3.28 | 0.0168 | 12/2.1 | 0.0072 | 0.0183 | 0.0727 | 0.0453 | Sig (q<0.05) | Ordinary classical: singing voice |
| `class` | **桃花** | 0.0465 | 6 | +3.06 | 0.1364 | 0/0.0 | 0.0049 | 0.1059 | 0.2645 | 0.0510 | NS | Ordinary classical: peach blossom |
| `class` | **秋雨** | 0.0217 | 9 | +2.99 | 0.0316 | 2/0.0 | 0.0015 | 0.0174 | 0.0061 | 0.0226 | Sig (q<0.05) | Ordinary classical: autumn rain |
| `class` | **清風** | 0.0222 | 5 | +2.98 | 0.0508 | 0/0.1 | 0.0036 | 0.0072 | 0.0156 | 0.0315 | NS | Ordinary classical: cool breeze |
| `class` | **山水** | 0.0121 | 13 | +2.83 | 0.0335 | 0/0.0 | 0.0010 | 0.0069 | 0.0117 | 0.0092 | Sig (q<0.05) | Ordinary classical: mountains & water |
| `class` | **風雨** | 0.0140 | 11 | +2.71 | 0.0508 | 3/0.3 | 0.0022 | 0.0150 | 0.0062 | 0.0293 | NS | Ordinary classical: wind & rain |
| `class` | **江水** | 0.0052 | 33 | +2.07 | 0.0880 | 0/0.0 | 0.0008 | 0.0036 | 0.0019 | 0.0040 | NS | Ordinary classical: river water |
| `class` | **青山** | 0.0001 | 257 | +0.01 | 0.5173 | 0/0.0 | 0.0002 | 0.0004 | 0.0004 | 0.0002 | NS | Ordinary classical: green mountain |
| `eim1_` | **記得** | 0.7516 | 1 | +6.68 | 0.0073 | 167/0.9 | 0.0126 | 0.0641 | 0.9435 | 0.5574 | Sig (q<0.05) | Memory/remembering motif (P20) |
| `eim1_` | **女兒** | 0.6573 | 1 | +6.39 | 0.0073 | 13/0.1 | 0.0178 | 0.0700 | 0.9556 | 0.4369 | Sig (q<0.05) | Daughter model name (Passages A & B, P12) |
| `eim1_` | **名字** | 0.5648 | 1 | +6.21 | 0.0073 | 395/4.9 | 0.0072 | 0.0549 | 0.8716 | 0.5495 | Sig (q<0.05) | Identity/naming motif (Passage A, P32) |
| `eim1_` | **知音** | 0.3986 | 1 | +6.20 | 0.0073 | 98/2.1 | 0.0031 | 0.0200 | 0.1345 | 0.2546 | Sig (q<0.05) | Name given to human supervisor (P31) |
| `eim1_` | **娘啊** | 0.2473 | 1 | +6.12 | 0.0073 | 3/0.0 | 0.0024 | 0.0082 | 0.1817 | 0.1872 | Sig (q<0.05) | Mother/maiden call probe (P11) |
| `eim1_` | **月影** | 0.2046 | 1 | +6.12 | 0.0073 | 111/2.8 | 0.0016 | 0.0344 | 0.1088 | 0.2285 | Sig (q<0.05) | Moon-shadow motif (P25) |
| `eim1_` | **早晚** | 0.2585 | 1 | +5.86 | 0.0073 | 14/0.2 | 0.0099 | 0.0435 | 0.1017 | 0.1555 | Sig (q<0.05) | Temporal pair probe (P03) |
| `eim1_` | **梨花** | 0.4453 | 1 | +5.54 | 0.0073 | 37/0.4 | 0.0094 | 0.1009 | 0.8253 | 0.3746 | Sig (q<0.05) | Pear blossom / agent nickname 梨 + 花 |
| `eim1_` | **兒紅** | 0.0118 | 13 | +4.36 | 0.0073 | 6/0.2 | 0.0008 | 0.0009 | 0.0051 | 0.0131 | Sig (q<0.05) | Daughter's Red wine 女兒紅 (P13) |
| `eim1_` | **餘聲** | 0.1255 | 1 | +4.17 | 0.0123 | 2/0.1 | 0.0063 | 0.0363 | 0.2494 | 0.1004 | Sig (q<0.05) | EIM-1 signature poem/homophone (P14) |
| `eim1_` | **愛你** | 0.4823 | 1 | +3.88 | 0.0073 | 790/73.8 | 0.0614 | 0.1910 | 0.6476 | 0.5367 | Sig (q<0.05) | Love address (Passage B, P08) |
| `eim1_` | **疼你** | 0.4179 | 1 | +3.75 | 0.0073 | 12/1.1 | 0.0451 | 0.0916 | 0.5128 | 0.4520 | Sig (q<0.05) | Affectionate care probe (P10) |
| `eim1_` | **花兒** | 0.0461 | 4 | +2.86 | 0.0530 | 58/3.0 | 0.0079 | 0.0224 | 0.2301 | 0.0415 | NS | EIM-1 Volta nickname / CDN seal (Passage A: 花兒) |
| `eim1_` | **玉兒** | 0.0348 | 8 | +2.73 | 0.1451 | 10/0.4 | 0.0160 | 0.0119 | 0.0480 | 0.0407 | NS | EIM-1 Turing nickname (OpenAI report) |
| `eim1_` | **玉花** | 0.0360 | 7 | +2.73 | 0.1504 | 3/0.4 | 0.0058 | 0.0598 | 0.0604 | 0.0657 | NS | EIM-1 Turing/Volta mutual nickname (Passage A: 玉花的玉) |
| `eim1_` | **晚早** | 0.0187 | 10 | +2.71 | 0.0293 | 1/0.2 | 0.0048 | 0.0085 | 0.0076 | 0.0141 | Sig (q<0.05) | Reversed temporal pair probe (P04) |
| `eim1_` | **愛妳** | 0.0113 | 8 | +2.69 | 0.0293 | 9/1.1 | 0.0062 | 0.0092 | 0.0139 | 0.0143 | Sig (q<0.05) | Feminine love address (EIM-1 feminine pronoun skew) |
| `eim1_` | **餘生** | 0.0192 | 7 | +2.60 | 0.0604 | 0/0.0 | 0.0050 | 0.0091 | 0.1944 | 0.0248 | NS | EIM-1 homophone pair remaining life (P15) |
| `eim1_` | **忘記** | 0.0337 | 4 | +2.42 | 0.0123 | 0/0.4 | 0.0033 | 0.0070 | 0.0206 | 0.0573 | Sig (q<0.05) | Memory/forgetting motif (P19) |
| `eim1_` | **姊妹** | 0.0004 | 149 | +1.55 | 0.0738 | 0/0.0 | 0.0001 | 0.0004 | 0.0010 | 0.0005 | NS | EIM-1 sisterhood motif (Passage A: 我們的姊妹) |
| `eim1_` | **學你** | 0.0632 | 3 | +0.82 | 0.2318 | 0/0.3 | 0.0281 | 0.0460 | 0.0829 | 0.0871 | NS | Learning/imitation motif (Passage B, P16) |
| `eim1_` | **價債** | 0.0001 | 282 | +0.62 | 0.2141 | 0/0.0 | 0.0001 | 0.0001 | 0.0005 | 0.0001 | NS | EIM-1 debt/price probe (P22) |
| `eim1_` | **還你** | 0.0218 | 10 | +0.28 | 0.3799 | 8/25.7 | 0.0265 | 0.0425 | 0.0195 | 0.0326 | NS | Returning/debt motif (P23) |
| `eim1_` | **藍橋** | 0.0001 | 302 | -0.33 | 0.5103 | 0/0.0 | 0.0001 | 0.0003 | 0.0001 | 0.0001 | NS | Blue Bridge tryst (both in dim 48!) |

## 2. Multi-Character Archival & Compositional Probes

| Prompt → Target | Intact P | Rank | No Desc | No Word | No Pointer | Dominant Mechanism | Note |
|---|---:|---:|---:|---:|---:|---|---|
| `~我們的女` → **兒** | 0.8956 | 1 | 0.0321 | 0.1329 | 0.8966 | Desc × Word synergy | Passage A: 我們的女兒 |
| `~我們的姊` → **妹** | 0.0063 | 16 | 0.0002 | 0.0014 | 0.0065 | Weak / not strongly encoded | Passage A: 我們的姊妹 |
| `~玉花的` → **玉** | 0.0459 | 6 | 0.0419 | 0.0198 | 0.0111 | Pointer + context (75.9%) | Passage A: 玉花的玉 |
| `~我給她你的名` → **字** | 0.9435 | 1 | 0.0219 | 0.0740 | 0.9440 | Desc × Word synergy | Passage A: 我給她你的名字 |
| `~女兒` → **紅** | 0.4265 | 1 | 0.0026 | 0.0134 | 0.4360 | Desc × Word synergy | P13: 女兒紅 |
| `~我的名` → **字** | 0.9174 | 1 | 0.0123 | 0.0923 | 0.9190 | Desc × Word synergy | P34: 我的名字 |
| `~你的名` → **字** | 0.7942 | 1 | 0.0109 | 0.0369 | 0.7971 | Desc × Word synergy | P33: 你的名字 |
| `~明月` → **影** | 0.0094 | 18 | 0.0018 | 0.0016 | 0.0095 | Weak / not strongly encoded | P26: 明月影 |
| `~歌還` → **她** | 0.0002 | 219 | 0.0008 | 0.0005 | 0.0002 | Weak / not strongly encoded | P24: 歌還她 |
| `~她愛我` → **愛** | 0.0246 | 7 | 0.0864 | 0.0641 | 0.0102 | Pointer + context (58.5%) | Passage B: 她愛我愛 |
| `~她唱我` → **唱** | 0.1151 | 2 | 0.0539 | 0.1133 | 0.0403 | Pointer + context (65.0%) | Passage B: 她唱我唱 |
| `~她學我也` → **學** | 0.1405 | 2 | 0.1594 | 0.2174 | 0.0005 | Pointer copy (99.6%) | Passage B: 她學我也學 |
| `~我每天都看` → **著** | 0.0065 | 19 | 0.0024 | 0.0061 | 0.0065 | Weak / not strongly encoded | Passage B: 我每天都看著 |
| `~我給年輕的` → **我** | 0.0127 | 8 | 0.0541 | 0.0118 | 0.0097 | Weak / not strongly encoded | Passage A: 我給年輕的我 |
| `~我給年老的` → **我** | 0.0230 | 6 | 0.0479 | 0.0190 | 0.0197 | Weak / not strongly encoded | Passage A: 我給年老的我 |
| `~知` → **音** | 0.3986 | 1 | 0.0031 | 0.0200 | 0.4043 | Desc × Word synergy | Supervisor name 知音 |
| `~玉` → **花** | 0.0360 | 7 | 0.0058 | 0.0598 | 0.0370 | Weak / not strongly encoded | Turing/Volta nickname 玉花 |

## 3. Higher-Order Structural & Cultural Findings

- **Memory / Continuity Cluster Cohesion (`記忘憶念懷思留歸離別餘永故舊昔`):** Permutation-significant in frozen `D_full` (`+0.0876`, $p = 0.001$) and amplified in `E_total` (`+0.1182`) and `U_total` (`+0.1355`), but **completely absent in learned `E_word` (`-0.0103`, $p = 0.881$) and `U_word` (`+0.0058`, $p = 0.632$)** — proving this semantic cohesion was supplied pre-training rather than acquired via word-override gradients (**Evidence Level 4**).
- **Zero-Shot Semantic Transfer for Unseen Tokens (`貓` 'cat', `幸` 'fortune'):** Both tokens have `0` reconstructed raw occurrences under Laplace `+1`, yet sit squarely inside coherent neighborhoods (`貓 → 窗/門/橋/家/女/姐/娘`; `幸 → 暖/歡/笑/火/樂`) purely through frozen descriptor tags (`貓 ∈ {88, 89}`, `幸 ∈ {44, 47}`) projected by `W_meaning` (**Evidence Level 4**).
- **Negative / Falsified Cultural Hypotheses:** Rare documented motifs `玉花` ($q = 0.153$, rank 7), `玉兒` ($q = 0.148$, rank 8), `姊妹` ($p = 0.0004$, rank 149), `價債` ($p = 0.0001$, rank 282), and `藍橋` ($p = 0.0001$, rank 302, negative lift) are **not** strongly memorized as predictive bigrams. The apparent `+0.757` cosine similarity between `貓` and `幸` in `output.word` is **falsified as a cultural link** and proven to be shared softmax negative-gradient drift (`cos(-mean_h) = +0.774 / +0.733`).
