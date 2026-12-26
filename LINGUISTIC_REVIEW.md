# Workstream 5: Chinese Linguistic Audit & Blinded Human Annotation Workflow

**Target Repository:** `./`  
**Primary Report Audited:** [PAPER_I_REPORT.md](PAPER_I_REPORT.md)  
**Audit Scripts & Data:** [ws5_linguistic_audit.py](audit/ws5_linguistic_audit.py), [ws5_linguistic_audit_results.json](audit/ws5_linguistic_audit_results.json), [ws5_recalculate_after_review.py](audit/ws5_recalculate_after_review.py)  
**Blinded Human Review Package:** [blinded_chinese_review.xlsx](audit/blinded_chinese_review.xlsx), [blinded_vocab_384.csv](audit/blinded_vocab_384.csv), [blinded_translations_idioms.csv](audit/blinded_translations_idioms.csv)  
**Separate Confidential Unblinding Key:** `audit/ws5_unblinding_key.json` *(withheld from this public release and `.gitignore`d to preserve blinding until independent human annotation is complete)*

---

> [!IMPORTANT]
> **CRITICAL EPISTEMIC BOUNDARY — AUTOMATED AUDIT vs. HUMAN VALIDATION**
>
> | Stage | Status | What Was Done |
> |---|---|---|
> | **Part A — Automated Chinese Linguistic Audit** | **COMPLETED** | Programmatic & lexical audit of all 384 entries in [vocab_384_annotated.json](results/vocab_384_annotated.json), the Phase 6C S→T conversion map and all 5,394 external poems, all 20 idioms & controlled prompts, cultural/gender claims, and Phase 4 probe/idiom-drift sensitivity analyses. |
> | **Part B — Independent Human Chinese Linguist Validation** | **NOT YET COMPLETED** | Strictly blinded multi-sheet Excel workbook ([blinded_chinese_review.xlsx](audit/blinded_chinese_review.xlsx)), UTF-8 BOM CSVs, hypothesis-free annotation instructions, separate unblinding key, and ready-to-run post-review recalculation script ([ws5_recalculate_after_review.py](audit/ws5_recalculate_after_review.py)) are prepared and verified, awaiting execution by one or more independent fluent human Chinese linguists. |
>
> **Do NOT cite Part A as independent human linguist validation.** Until a qualified human Chinese linguist completes [blinded_chinese_review.xlsx](audit/blinded_chinese_review.xlsx) and [ws5_recalculate_after_review.py](audit/ws5_recalculate_after_review.py) is run on their completed annotations, Limitation §7.2 of [PAPER_I_REPORT.md](PAPER_I_REPORT.md) remains open.

---

## Executive Summary of Automated Audit Findings

1. **Systematic English-Gloss Heuristic Bugs in Phase 4 (`vocab_384_annotated.json`):** Auditing all `384` vocabulary entries (`376` content characters + `8` control/punctuation tokens) flags **`77 / 376` (`20.5%`) primary POS disagreements** and **`69 / 376` (`18.4%`) primary semantic disagreements** (`106 / 376` total label disagreements; automated agreement vs. existing labels: POS $\kappa = 0.7356$, SEM $\kappa = 0.7529$). Notably, **`28` clear POS misclassifications** stem directly from the English-gloss substring fallback in [phase4_geometry.py](src/phase4_geometry.py#L51-L58): core verbs (`是`, `有`, `聞`, `疼`, `醉`, `搬`, `覺`, `繡`, `完`, `盡`, `識`, `像`, `戀`) and function/adverb/interrogative words (`每`, `猶`, `共`, `然`, `怎`, `越`, `復`, `夠`) fell into `else: noun`, while canonical nouns/adjectives (`情` *"feeling"*, `意` *"meaning"*, `盈` *"brimming"*, `餘` *"remaining"*) were misclassified as `verb` because their English glosses contained `"ing"`, and orthographic variants `裏` (`id=45`) vs. `裡` (`id=154`) received *different* POS labels (`noun` vs. `function`) solely because `裡`'s gloss `"inside (var.)"` contained `"("`.
2. **Core Phase 4 Scientific Conclusions Are *Strengthened*, Not Weakened, Under Label Cleanup & Polysemy Filtering:** Re-running the exact Phase 4 5-fold CV linear probes across 5 sensitivity scenarios shows that fixing the automated-audit POS/SEM errors raises frozen `1_descriptors` POS accuracy by **`+10.1` percentage points (`64.9% → 75.0%`)** and `3_input_proj_desc` to **`75.3%`** (`81.6%` when excluding major polysemy; `89.3%` on strictly unambiguous `poly=0` characters), while `2_input_word` (`21.0%`) and `5_output_word` (`20.2%`) remain flat at chance. **V2 (REVISED)** ("categorical signal lives in frozen/projected descriptors; word tables are at chance") becomes *even stronger*, and **V3 (H6 UNSUPPORTED)** remains invariant across all polysemy tiers (`min BH-FDR q = 0.0689` on all 376, `0.2808` on `poly < 2`, `0.1684` on `poly == 0`).
3. **Critical S→T Conversion Bugs in Phase 6C (`SIMP_TO_TRAD_DAUGHTER`):** AST inspection of [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L50-L167) exposes **`80` duplicate keys** (including **`3` conflicting duplicates**: `发 → 髮/發/髮/髮`, `只 → 只/隻/只`, `余 → 余/餘`) and **`20` completely missing Simplified counterparts** of Daughter's own 384-character vocabulary (notably `着→著`, `将→將`, `与→與`, `没→沒`, `随→隨`, `谢→謝`, `带→帶`, `学→學`, `于→於`, `复→復`), causing **`2,539` preventable OOV (`<unk>`) losses** across the 3 converted sub-corpora (`106` inside the exact 400-poem evaluation slice). Worse, unconditional one-to-many S→T mappings corrupt `云 → 雲` on **`152` Yuan Qu opera stage directions** (`(末云)` / `(旦云)` / `(云)` = *"speaks:"* turned into *"cloud"*!), map `里 → 裡` on **`153` distance/village tokens** (`千里`, `萬里`, `故里`), and map `发 → 髮` on **`82 / 112` (`73%`) occurrences of `發`** (*"emit/bloom/start"* falsely turned into in-vocab *"hair"*!). Inside the exact 400-poem evaluation set (`10,512` in-vocab targets), `334` targets (`3.18%`) are touched by one-to-many S→T characters (with `14` heuristically confirmed false-sense corruptions: `7` `發→髮`, `5` `里→裡`, `2` Yuan Qu `(云)→雲`), while the `n=200` zero-conversion native Tang control remains completely unaffected.
4. **Idioms, Prompts & Cultural/Gender Nuance:** None of the `20` items labeled "idioms" in [phase6b_experiments_abc.py](src/phase6b_experiments_abc.py#L317-L321) are traditional 4-character *chéngyǔ* (成語): `14` are lexicalized disyllabic words (`女兒`, `原來`, `記得`, `歲月`, `梨花`, etc.), `2` are literary poetic collocations (`蝶衣`, `情債`), and `4` (`愛你`, `喚你`, `買花`, `鈴聲`) are compositional V+O/N+N phrases. Controlled patching prompts in [phase5_mechanistic.py](src/phase5_mechanistic.py#L276-L351) include tautologies (`~今夜的夜`, 5% of `order_sensitivity` pairs) and ungrammatical random-token lead-ins (`~我[rand_5..99]。`). Finally, the gender/kinship framing in [PAPER_I_REPORT.md](PAPER_I_REPORT.md) (§2.4) and Figure 3 ([generate_figures_v2.py](src/generate_figures_v2.py#L116-L119)) must be caveated: `兒` (`544`) is labeled under *"Female kinship present"* in Figure 3, yet **`>70%`** of Daughter's own `兒` tokens are the affectionate diminutive *erhua* suffix (`月兒` 49.5%, `花兒` 15.8%, `枝兒` 3.8%) rather than kinship; `妳` (`235`) and `她` (`91`) are 20th-century vernacular Traditional Chinese forms (proving modern vernacular/lyric influence alongside classical imagery); classical *guiyuan* / *Huajianji* boudoir verse conventionally uses male-authored female personas addressing `君` (`202`, omitted from male/female tallies); and the `0/11` male kinship count reflects both thematic focus and the tight `V=384` vocabulary cutoff.

---

# PART A — Automated Linguistic Assessment (COMPLETED)

## 1. Comprehensive Audit of All 384 Characters (`vocab_384_annotated.json`)

### 1.1 Quantitative Summary Across All 384 Entries

| Audit Dimension | Count | % of 376 Content Chars | Notes |
|---|---:|---:|---|
| Total vocabulary entries | `384` | — | `376` content chars + `8` `punct_ctrl` (`~ ＊ 。 ， \n ␣ ？ ！`) |
| **Polysemy Level 0** (clear / monosemous) | `131` | `34.8%` | Strictly clean with zero flags: `103` (`27.4%`) |
| **Polysemy Level 1** (minor dual POS / sense) | `135` | `35.9%` | One dominant role plus secondary POS/sense |
| **Polysemy Level 2** (major polysemy / polyphone / context-dependent) | `110` | `29.3%` | Requires context or multi-label representation |
| **Multi-reading polyphonic characters (破音字)** | `70` | `18.6%` | Single pinyin reading given in [vocab_384_annotated.json](results/vocab_384_annotated.json) |
| **Register: Both Classical & Vernacular** | `264` | `70.2%` | Shared core usage across eras |
| **Register: Classical / Literary dominant** | `62` | `16.5%` | E.g., `吾, 汝, 君, 之, 於, 兮, 亦, 昔, 猶, 歸, 喚, 盈, 餘` |
| **Register: Vernacular dominant** | `32` | `8.5%` | E.g., `妳, 她, 的, 嗎, 呀, 呢, 吧, 啦, 嘛, 這, 那, 們, 疼, 搬` |
| **Register: Classical ↔ Vernacular shift** | `18` | `4.8%` | E.g., `是, 還, 別, 聞, 了, 沒, 見, 走, 去, 越, 甚, 教, 價, 兒, 子, 娘, 他, 也` |
| **Flagged POS primary disagreement** | `77` | `20.5%` | Existing vs. automated audit POS exact match = `79.52%`, $\kappa = 0.7356$ |
| **Flagged SEM primary disagreement** | `69` | `18.4%` | Existing vs. automated audit SEM exact match = `81.65%`, $\kappa = 0.7529$ |
| **Any primary label disagreement (POS or SEM)** | `106` | `28.2%` | — |
| **Direct English-gloss fallback heuristic bugs** | `28` | `7.4%` | Caused by [phase4_geometry.py](src/phase4_geometry.py#L51-L58) |
| **Gloss or Pinyin accuracy issues** | `6` | `1.6%` | `侯` (*marquis/wait*), `得`, `姊`, `梨`, `桃`, `漢` |
| **Orthographic variant labeling inconsistencies** | `3` | `0.8%` | `裏` (`noun`) vs. `裡` (`function`); `兒` (`noun`) vs. `子` (`function`) |

### 1.2 The 28 Direct English-Gloss Heuristic Bugs in `phase4_geometry.py`

In [phase4_geometry.py](src/phase4_geometry.py#L51-L58), any character absent from the small hand-coded sets fell through to an English-gloss substring matcher:
- `if any(k in low for k in ("(", "part.", "class.", "suffix", "modal")): roles.append("function")`
- `elif any(k in low for k in ("ing", "to ", "make", "give", "take", "wear", "walk", "turn", "fall", "rise")): roles.append("verb")`
- `else: roles.append("noun")`

This produced three distinct classes of clear errors (all `28` listed below):

| Bug Mechanism | IDs & Characters (Bias Count) | Phase 4 Label | Automated Audit Label | Empirical Evidence / Linguistic Explanation |
|---|---|---|---|---|
| **Fallback `else → noun` on core verbs** | `22 是`(538), `40 有`(292), `126 聞`(62), `145 像`(46), `149 識`(32), `167 疼`(38), `180 盡`(27), `223 戀`(24), `247 醉`(22), `268 完`(14), `352 搬`(12), `363 繡`(7), `369 覺`(11) | `noun` | `verb` | `是` (*is/be*: `也是你`), `有` (*have*: `沒有`), `疼` (*dote on*: `疼你` 42%), `聞` (*hear*: `聞君/聞聲`), `覺` (*feel*: `覺得`), `搬` (*move*), `醉` (*drunk*) are unmistakably verbs, never primary nouns. |
| **Fallback `else → noun` on function / adv / pronoun / adj** | `91 每`(98), `185 猶`(32), `245 共`(23), `252 然`(20), `260 怎`(18), `261 越`(19), `315 夠`(14), `338 復`(13) | `noun` | `function` / `adj_adv` / `pronoun` | `怎` is an interrogative pronoun (`怎麼`); `每` (*every*), `猶` (*still/as if*), `然` (*thus/-ly*), `越` (*the more*) are function words; `共` (*together*), `夠` (*enough*), `復` (*again*) are adverbs/adjectives. |
| **Substring `"ing"` / `"take"` → false `verb`** | `109 盈`(97, *"brimm**ing**"*), `221 餘`(22, *"remain**ing**"*), `230 意`(23, *"mean**ing**"*), `285 情`(10, *"feel**ing**"*), `292 將`(15, *"will/**take**"*) | `verb` | `adj_adv` / `noun` / `function` | `情` (*emotion*) and `意` (*meaning/intent*) are quintessential abstract nouns; `盈` (*brimming*, `盈盈`) and `餘` (*remaining*, `餘聲/餘音`) are adjectives; `將` (*will/disposal*) is auxiliary/preposition. |
| **Substring `"("` / `"suffix"` → variant split** | `154 裡`(48, *"inside **(var.)**"*), `282 子`(16, *"child / **suffix**"*) | `function` | `noun` (dual `function`) | `裡` (`id=154`) and `裏` (`id=45`, `noun`) are identical Traditional orthographic variants (`戲裏/戲裡`, `眼裏/眼裡`), yet got opposite POS tags! Similarly `子` (`function`) vs. `兒` (`noun`). |

### 1.3 Additional High-Impact POS, Semantic, Polysemy & Gloss Findings

- **High-frequency POS inversions beyond the fallback bug:**
  - `16 還` (`638`): tagged `verb` (`hái/huán`), yet in Daughter's generated text overwhelmingly vernacular adverb `hái` (*"still"*: `還在`, `還記`, `還愛`, `還是`); classical poetry uses both `huán` (*"return"*) and `hái`.
  - `23 夢` (`549`): tagged unambiguous `verb` (`ambiguous_pos: false`), yet overwhelmingly a poetic noun (*"dream"*: `夢裏`, `一夢`, `如夢`) with secondary verbal use.
  - `64 相` (`137`): tagged `verb`, yet in Daughter (`相知`, `相思`, `相逢`, `相忘`) 100% of top bigrams use reciprocal adverb `xiāng` (*"mutually"*); secondary polyphone `xiàng` (*"appearance/minister"*).
  - `55 候` (`176`): tagged `noun/action_state`; 76% of Daughter uses are `時候` (*"time"*), plus verb `等候` (*"wait"*).
  - `94 們` (`108`): tagged `pronoun`, actually a bound plural suffix (`function`).
  - `284 笑` (`16`): tagged `noun` due to `HUMAN_KIN` priority; primarily `verb` (*"smile/laugh"*).
  - `362 昔` (`9`), `377 季` (`10`), `370 雙` (`10`): tagged `noun/action_state` instead of `time_num/time` (*"long ago"*, *"season"*, *"pair/double"*).
- **Semantic bucket leaks (`action_state` catch-all):** Because any character outside five small sets defaulted to `action_state`, body/nature/structural/time words leaked into `action_state`: `135 頭` (*head*, missed in `HUMAN_KIN`), `337 地` (*earth / -ly*), `308 漢` (*Milky Way / Han*), `324 路` (*road*), `192 世` (*world/lifetime*), `87 音` (*sound*, while `30 聲` and `35 歌` were in `human_body`), plus five function words (`67 麼`, `97 亦`, `141 個`, `174 朵`, `190 兮`) that got `pos=function` via fallback while retaining `sem=action_state` instead of `structural`.
- **Gloss & Pinyin issues (`6` characters):**
  1. `295 侯` (`hóu`, glossed `"marquis / wait"`): **conflates `侯` (`hóu`, marquis/noble) with `候` (`hòu`, wait/time, `id=55`)**. In Standard Traditional Chinese these are distinct characters (note Daughter predicts `侯→君` 10%, vs. `時→候` 38% and `等→候` 7%).
  2. `25 得` (pinyin `dé`, gloss `"get / must"`): omits the dominant neutral-tone complement particle `de` (`記得` accounts for 70% of Daughter's `得` tokens!).
  3. `127 姊` (pinyin `zǐ`): lists PRC Putonghua reading rather than Taiwan Traditional Guoyu `jiě` (where `姊` coexists with `姐`).
  4. `117 梨` & `289 桃`: glossed `"pear blossom"` and `"peach blossom"` rather than `"pear"` and `"peach"` (blossom requires `梨花`/`桃花`).
  5. `308 漢`: glossed `"Milky Way / Han"`, tagged `action_state`; Daughter predicts `漢字`/`漢家`/`漢衣` alongside poetic `銀漢`.
- **Key Polyphonic Characters (破音字, `70` total) with single-reading truncation:** `還 (hái/huán)`, `長 (cháng/zhǎng)`, `重 (zhòng/chóng — Daughter uses 重來/幾重 chóng!)`, `相 (xiāng/xiàng)`, `為 (wèi/wéi)`, `得 (de/dé/děi)`, `著 (zhe/zháo/zhuó/zhù)`, `樂 (lè/yuè)`, `朝 (zhāo/cháo)`, `曲 (qǔ/qū)`, `更 (gèng/gēng — 三更!)`, `將 (jiāng/jiàng)`, `教 (jiāo/jiào — causative 教人/教你!)`, `處 (chù/chǔ)`, `覺 (jué/jiào)`, `地 (dì/de)`, `行 (xíng/háng)`, `分 (fēn/fèn)`, `和 (hé/hè)`, `好 (hǎo/hào)`, `當 (dāng/dàng)`, `少 (shǎo/shào)`, `了 (le/liǎo)`, `沒 (méi/mò)`, `見 (jiàn/xiàn)`, `都 (dōu/dū)`, `空 (kōng/kòng)`, `別 (bié/biè)`, `幾 (jǐ/jī)`, `中 (zhōng/zhòng)`.
- **Literary / Poetic Conventions (`28` flagged):** `青絲` (*dark/lustrous black hair*, top bigram after `青` at 15% — NOT literal *"blue-green silk"*), `女兒紅` (Shaoxing bridal wine / daughter's red), `玉` (poetic purity/beauty epithet), `煙` (*mist/haze* rather than modern *tobacco/smoke*), `塵` (*mortal world* `紅塵`), `絲` (poetic pun with `思` *longing*), `情債`/`無價`/`買花`/`買酒` (lyric romantic motifs).

---

## 2. Phase 4 Linear Probe & Idiom-Drift Sensitivity Analysis (V2 / H5 & V3 / H6)

To quantify how sensitive [PAPER_I_REPORT.md](PAPER_I_REPORT.md) §2.4's Phase 4 claims are to annotation noise and polysemy *prior* to human review, we re-ran the exact 5-fold stratified CV logistic regression probes (`C=0.5`, `StandardScaler`, `seed=10400`, 1,000× bootstrap 95% CIs, plus log-frequency residualization) and the 8 BH-FDR idiom-drift correlation tests across 5 controlled label/subset regimes ([ws5_linguistic_audit_results.json](audit/ws5_linguistic_audit_results.json)):

### 2.1 Linear Probe Sensitivity Across Representation Spaces (POS & SEM)

| Regime (`n` content chars) | Freq-Only POS | `1_descriptors` POS `[95% CI]` (f-ctrl) | `3_in_proj_desc` POS `[95% CI]` (f-ctrl) | `6_out_proj_desc` POS `[95% CI]` (f-ctrl) | `7_unembed` POS `[95% CI]` (f-ctrl) | `2_input_word` POS | `5_output_word` POS | `3_in_proj_desc` SEM `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Original Phase 4 (`n=376`)** | `38.0%` | `64.9%` `[60.1,69.7]` (`65.2%`) | `68.4%` `[63.8,72.9]` (`66.0%`) | `67.3%` `[62.8,71.8]` (`67.3%`) | `68.9%` `[63.8,73.1]` (`64.9%`) | `20.5%` | `26.3%` | `73.1%` `[68.9,77.4]` |
| **B. Orig., excl. major poly (`n=266`)** | `36.8%` | `69.6%` `[63.9,74.8]` (`69.2%`) | `73.3%` `[68.1,78.2]` (`71.1%`) | `72.2%` `[66.5,77.8]` (`69.9%`) | `71.8%` `[66.2,77.1]` (`72.2%`) | `21.8%` | `27.4%` | `73.3%` `[68.1,78.2]` |
| **C. Orig., strictly clear `poly=0` (`n=131`)** | `39.7%` | **`85.5%`** `[79.4,90.8]` (`82.4%`) | **`89.3%`** `[84.0,93.9]` (`87.0%`) | **`89.3%`** `[84.0,93.9]` (`85.5%`) | `84.7%` `[78.6,90.1]` (`82.4%`) | `29.0%` | `36.6%` | **`84.7%`** `[78.6,90.1]` |
| **D. Automated-Audit Revised (`n=376`)** | `27.1%` | **`75.0%`** `[70.2,79.5]` (`74.7%`) | **`75.3%`** `[70.7,79.3]` (`76.1%`) | **`76.6%`** `[72.1,80.6]` (`73.9%`) | `74.5%` `[70.0,78.7]` (`72.9%`) | `21.0%` | `20.2%` | **`77.9%`** `[73.9,81.9]` |
| **E. Audit Revised, `poly < 2` (`n=266`)** | `31.6%` | **`80.5%`** `[75.6,85.0]` (`80.1%`) | **`81.6%`** `[76.7,85.7]` (`83.1%`) | **`83.8%`** `[79.7,88.0]` (`85.7%`) | `82.3%` `[77.8,86.8]` (`82.7%`) | `26.3%` | `21.4%` | **`80.1%`** `[75.2,85.0]` |

**Key Diagnostic Takeaway:** Fixing the 28 English-gloss fallback bugs and obvious POS/SEM errors causes frozen `1_descriptors` POS probe accuracy to jump **`+10.1` percentage points (`64.9% → 75.0%`)**—and `6_output_proj_desc` to **`76.6%`**—while `2_input_word` (`21.0%`) and `5_output_word` (`20.2%`) actually *drop* further toward chance (`5_output_word`: `26.3% → 20.2%`), and the frequency-only baseline drops (`38.0% → 27.1%`). This proves Daughter's frozen `descriptors` already encoded true Chinese POS geometry far more faithfully than Phase 4's noisy heuristic labels could measure, reinforcing the paper's revised V2 conclusion.

### 2.2 V3 (H6) Idiom-Drift Correlation Sensitivity Under Polysemy Filtering

| Subset (`n`) | `div_desc_unemb` vs `max_pmi` (Spearman $r$, $p$, BH-FDR $q$) | `div_emb_unemb` vs `max_cond` (Spearman $r$, $p$, BH-FDR $q$) | Min BH-FDR $q$ Across All 8 Tests | V3 Verdict |
|---|---:|---:|---:|---|
| All 376 content chars | $r = -0.1051$, $p = 0.0416$, $q = 0.1110$ | $r = +0.1353$, $p = 0.0086$, $q = 0.0689$ | `0.0689` (n.s.) | **UNSUPPORTED** |
| Low-polysemy (`poly < 2`, `n=266`) | $r = -0.0722$, $p = 0.2408$, $q = 0.4235$ | $r = +0.1286$, $p = 0.0361$, $q = 0.2808$ | `0.2808` (n.s.) | **UNSUPPORTED** |
| Strictly clear (`poly == 0`, `n=131`) | $r = -0.0334$, $p = 0.7053$, $q = 0.7179$ | $r = +0.1779$, $p = 0.0421$, $q = 0.1684$ | `0.1684` (n.s.) | **UNSUPPORTED** |

---

## 3. Audit of Simplified-to-Traditional (S→T) Conversion in Phase 6C

Inspecting `SIMP_TO_TRAD_DAUGHTER` in [phase6c_cdn_and_external_corpus.py](src/phase6c_cdn_and_external_corpus.py#L50-L167) (`840` unique keys, `349` non-identity mappings) via Python AST and scanning all `5,394` external poems in `data/external_poetry/*.json` reveals three concrete software/linguistic defects:

### 3.1 Duplicate & Conflicting Dictionary Keys (`80` total, `3` conflicting)

| Simplified Key | Source Lines & Values in `phase6c` | Effective Final Value | In Daughter Vocab | Linguistic Consequence |
|---|---|---|---|---|
| **`发`** | L58 `髮`, L59 `發`, L60 `髮`, L126 `髮` | **`髮`** (*hair*) | `髮` (`id=143`) yes; `發` no | **False in-vocab corruption:** Every `發` (*emit/bloom/start*, e.g., `花发`, `争发`, `催发`, `发出`, `连发`) is silently corrupted into in-vocab `髮` (*hair*) instead of OOV `<unk>`! |
| **`只`** | L60 `只`, L60 `隻`, L80 `只` | **`只`** (*only*) | `只` (`id=168`) yes; `隻` no | Maps every classifier `隻` (`一只船`, `两只`) into adverb `只` (*only*). |
| **`余`** | L83 `余`, L159 `餘` | **`餘`** (*surplus*) | `餘` (`id=221`) yes; `余` no | Maps classical 1st-person pronoun `余` (*I/me*) into `餘` (*remaining*). |

### 3.2 Twenty-One Missing or Mismatched Simplified Counterparts of Daughter's Own 384-Char Vocabulary

Twenty Simplified characters whose Traditional counterparts exist inside Daughter's 384-character vocabulary were **completely omitted** from `SIMP_TO_TRAD_DAUGHTER`, turning `2,539` valid in-vocabulary tokens across Song Ci, Huajianji, and Yuan Qu into `<unk>` (`id=1`):
- **Missing (`20`):** `着→著` (`id=110`), `将→將` (`292`), `与→與` (`121`), `于→於` (`256`), `没→沒` (`119`), `随→隨` (`214`), `谢→謝` (`266`), `带→帶` (`342`), `学→學` (`228`), `闻→聞` (`126`), `样→樣` (`122`), `经→經` (`291`), `戏→戲` (`216`), `汉→漢` (`308`), `够→夠` (`315`), `换→換` (`335`), `诉→訴` (`336`), `复→復` (`338`), `吗→嗎` (`24`), `页→頁` (`304`).
- **Mismatched variant (`1`):** `里` is mapped unconditionally to `裡` (`id=154`, bias count `48`) rather than either contextually preserving `里` (`id=239`, *"mile/village"*: `千里`, `萬里`, `故里`) or mapping locative *"inside"* to Daughter's `5.4×` more frequent variant `裏` (`id=45`, bias count `259`).

### 3.3 Quantitative Impact Across All External Corpora & Exact 400-Poem Evaluation Set

| Sub-Corpus | S→T Applied? | Clipped Chars ($\ge 16$) | Non-Identity S→T Hits | 1-to-Many Ambiguous Tokens | Missing-Vocab OOV Losses | Heuristic High-Confidence Corruptions |
|---|---:|---:|---:|---:|---:|---|
| **Classical Tang** (`n=2,366`) | No (`zh-Hant`) | `135,531` | `0` | `0` | `0` | None (zero conversion) |
| **Song Ci** (`n=1,280`) | Yes | `106,759` | `21,277` | `3,201` | `706` | `87` `里→裡` (*mile/village*), `39` `發→髮` (vs. `19` true `髮`), `1` `后→後` (*sovereign*) |
| **Huajianji** (`n=248`) | Yes | `12,972` | `2,861` | `335` | `88` | `14` `里→裡`, `8` `發→髮` (100% of `发`!) |
| **Yuan Qu** (`n=1,500`) | Yes | `109,698` | `18,322` | `4,119` | `1,745` | **`152` `(末云)/(云)→雲` stage directions**, `52` `里→裡`, `35` `發→髮` (vs. `11` true `髮`), `4` `后→後` |
| **Exact 400-Poem Eval Set** (`10,512` in-vocab targets) | Mixed (`251` mapped, `149` native Tang) | `17,748` positions | — | **`392` total (`334` = `3.18%` of in-vocab targets)** | **`106`** (`着`: 29, `将`: 18, `与`: 13, `随`: 7, `谢`: 6, `带`: 6, `学`: 5, ...) | `7` `發→髮` (vs. `1` true `髮`), `5` `里→裡`, `2` Yuan Qu `(云)→雲` |

**Assessment of Impact on Experiment D Conclusions:** Because `3.18%` of evaluated in-vocab targets (`334 / 10,512`) are touched by one-to-many S→T characters—and the `≥ 50%` coverage filter screened out most stage-direction-heavy Yuan Qu *zaju* scripts—the qualitative mechanistic replications in Experiment D (baseline sensitivity, `L0H0↔L1H0` backup, Pointer split-key induction on repeats, rare-char bypass) are unlikely to be artifacts of S→T noise, especially given the `n=200` zero-conversion native Tang control. However, the missing `20` vocab mappings (`106` OOV losses, including `29` `着→著` and `18` `将→將`), the `7/8` false `發→髮` corruptions, and the `里→裡` distortion should be corrected using a context-aware converter (e.g., OpenCC) or reported explicitly in any future revision, and `149` real context-in-line examples have been placed into **Sheet `4_S2T_Ambiguity_Check`** for human verification.

---

## 4. Audit of Manuscript Idioms, Controlled Prompts, Translations & Cultural/Gender Claims

### 4.1 Audit of the 20 "Idioms" (`phase6b_experiments_abc.py` & `phase5_mechanistic.py`)

In strict Chinese linguistics, **"idiom"** typically refers to fixed 4-character *chéngyǔ* (成語) or idiomatic *guànyòngyǔ* (慣用語). **Zero (`0 / 20`)** of Daughter's 20 test items are *chéngyǔ*; rather, they are high-PMI **disyllabic lexicalized words, poetic collocations, and compositional bigrams**:

| Category | Count | Items | Linguistic Assessment |
|---|---:|---|---|
| **Lexicalized disyllabic words / fixed compounds** | `14` | `女兒`, `原來`, `親愛`, `今年`, `去年`, `歲月`, `記得`, `真的`, `沒有`, `名字`, `第一`, `歸來`, `昨日`, `梨花` | Valid high-association lexical units (note `今年/去年/昨日/真的` are also transparent/compositional). |
| **Literary / poetic collocations** | `2` | `蝶衣`, `情債` | Authentic literary/romantic poetic tropes (*butterfly wings/robe*; *debt of love*). |
| **Compositional V+O or N+N phrases** | `4` | `愛你`, `喚你`, `買花`, `鈴聲` | **Not fixed idioms:** ordinary compositional verb-object clauses (`love you`, `call you`, `buy flowers`) or transparent N+N (`bell sound`). |

**Recommendation for Manuscript Terminology:** Rename *"idioms"* / *"20-idiom completion"* to **"high-PMI disyllabic lexical compounds and collocations"** (or stratify results across lexicalized compounds vs. compositional bigrams after Sheet 3 human validation).

### 4.2 Grammaticality & Design Audit of Controlled Chinese Prompts (`phase5_mechanistic.py`)

| Patching Category | Prompt Template | Grammaticality & Design Findings |
|---|---|---|
| **`order_sensitivity`** (`400` pairs) | `~去年/今夜 的 [月/花/風/雪/夢/歌/夜/春/玉/影]` → `。` vs. `~的 去/今 [N] 年/夜` | **Semantic tautology & awkwardness:** `~今夜的夜` (*"tonight's night"*) occurs in **20 / 400 pairs (5%)**; `~今夜的春` (*"tonight's spring"*) and `~去年的玉/影` are unnatural. Also, corrupt `~的...` starts a poem with possessive particle `的`, creating an extreme syntactic violation rather than a meaning-preserving reorder. |
| **`pronoun_selection`** (`400` pairs) | `~我 [rand 5..99] 。 我 [愛/喚/問/聽/想/念/見/送]` → `你` | **Ungrammatical lead-in:** `rand(5..99)` samples punctuation (`\n`, `，`, `␣`, `？`, `！`) and particles (`的`, `嗎`, `呀`, `呢`), generating nonsensical prefixes like `~我，。我愛`. Also locks target exclusively to `你` (`id=4`), omitting feminine `妳` (`28`) and poetic `君` (`48`). |
| **`reduplication`** (`400` pairs) | `~XX。X` → `X` (`16` chars) | Artificial priming frame; `白白` means adverb *"in vain"* in modern Mandarin rather than reduplicated color *"white"*; `戀戀` and `念念` normally occur inside 4-char idioms (`戀戀不捨`, `念念不忘`). |
| **`idiom_completion`** (`400` pairs) | `~[rand 10..119]。~[A]` → `[B]` | Injects a second `<start>` token `~` mid-sequence after a random 1-character "poem". |
| **Fig 11 Poem #27** (`phase5_supplement.json`) | `~長歲月。\n一句一年。\n有誰。\n來歲月。\n每月不會。還是女兒\n我記得你說。\n一年一歲一年。\n我愛` | Fragmentary modern-vernacular lyric pastiche (`來歲月。`, `每月不會。` are syntactically broken), mixing contemporary vernacular (`我記得你說`, `還是女兒`) with temporal refrains (`一年一歲一年`). |
| **Exploratory prompts** (`explore_all_5.py`) | `~今夜的月`, `~女兒`, `~盈盈`, `~買花`, `~買酒`, `~情債` | Natural and idiomatic Chinese poetry/lyric fragments. |

### 4.3 Audit of Cultural, Historical & Gender/Kinship Claims

1. **Gender & Kinship Interpretation ([PAPER_I_REPORT.md](PAPER_I_REPORT.md) §2.4 & Figure 3 [generate_figures_v2.py](src/generate_figures_v2.py#L116-L119)):**
   - **Mislabeling of `兒` (`544`):** Figure 3 labels `兒(544)` directly under *"Female kinship present: 兒(544), 娘(43), 女(34), 姊(20), 妹(9), 姐(5)"*. Empirically in Daughter's own 1,000 generated poems, **`>70%`** of `兒` tokens are the **diminutive/*erhua* suffix** (`月兒` 49.5%, `花兒` 15.8%, `枝兒` 3.8%) vs. only `3.6%` in `女兒`, and historically `兒` is child/son/boy or gender-neutral diminutive.
   - **20th-Century Traditional Chinese Vernacular Markers (`妳`, `她`):** Both `妳` (`235`, feminine 2nd-person pronoun, specifically Taiwan/HK Traditional Chinese orthography) and `她` (`91`, coined 1918 by Liu Bannong) are **modern vernacular innovations completely absent from pre-modern classical Chinese poetry**. Their high bias counts—alongside `我/你/的/了/嗎/記得/真的/沒有`—indicate that Daughter's lexicon blends contemporary/modern Traditional Chinese vernacular lyrics with classical poetic imagery.
   - **Classical *Guiyuan* (閨怨) & *Huajianji* (花間集) Persona Conventions + Omission of `君` (`202`):** Classical boudoir/romantic poetry was largely authored by male literati adopting a female speaker addressing a male beloved (`君` = *"my lord / poetic you"*, bias count `202` — the 5th most frequent pronoun/addressee, omitted from the gender/kinship tally, alongside `童` `13`, `子` `16`, `侯` `16`, `漢` `6`).
   - **Vocabulary-Cutoff Confound:** With `V = 384`, the `0 / 11` absence of `父爸兄哥弟男夫叔伯公爺` reflects both thematic specialization (romantic/daughter-themed lyric vocabulary) and the sharp `384`-character frequency cutoff; it cannot by itself establish complete absence from an unobserved larger corpus.
2. **Classical Genre Claims ([PAPER_I_REPORT.md](PAPER_I_REPORT.md) Abstract & §5.1–§5.2):**
   - **"Strict Tang *lüshi*" overstates genre purity:** While Tang regulated verse (*jìntǐshī* 近體詩: *lüshi* 律詩 & *jueju* 絕句) does discourage unintentional lexical repetition (*bìfù* 避複, with recognized exceptions for reduplicatives *diézì* 疊字 and deliberate rhetorical echoes), the three Tang JSON files loaded in Phase 6C (`tang300.json`, `poet_tang_0.json`, `poet_tang_1000.json`) mix *lüshi*, *jueju*, *gushi* (古詩), and *yuefu* (樂府) ballads—not strictly *lüshi* alone.
   - **Song Ci & Yuan Qu heterogeneity:** `song300.json` + `ci_song_0.json` mix *wǎnyuē* (婉約, delicate/romantic) and *háofàng* (豪放, heroic/unrestrained) lyrics. Crucially, `yuanqu.json` mixes *sǎnqǔ* (散曲, standalone vernacular lyrics) with *zájù* (雜劇, theatrical drama scripts containing prose stage directions like `(末云)` and `(正旦唱)`), which directly triggered the `云 → 雲` S→T corruption.
   - **Trade/Debt Cluster (`買/賣/債/價/換`):** Should be framed as conventional Chinese poetic/lyric metaphors (`買花`, `買酒`, `賣花聲`, `無價`, `情債`) rather than economic/commercial vocabulary.

---

# PART B — Independent Human Chinese Linguist Validation (NOT YET COMPLETED — BLINDED WORKFLOW READY)

> [!WARNING]
> **Status:** Human annotation has **NOT** been executed yet. The deliverables below constitute a complete, audit-verified, strictly blinded protocol ready to hand directly to one or (ideally) two independent fluent Traditional & Classical Chinese linguists.

## 5. Blinded Human Reviewer Protocol & Workbook Architecture

### 5.1 Blinding Invariants (Verified Programmatically)
- **Zero label/metric leakage:** Automated verification confirmed all `384` rows of Sheet `2_Blinded_Vocab_384` and [blinded_vocab_384.csv](audit/blinded_vocab_384.csv) contain **only** `blind_id` (`V001`–`V384`) and `character`, with zero existing POS/SEM labels, zero bias/frequency counts, zero pinyin hints (preventing single-reading bias on polyphonic characters!), zero model metrics, and zero mention of Daughter's weights, descriptor probes, V2/V3/H5/H6, or gender hypotheses.
- **Deterministic randomization:** All three annotation sheets were independently shuffled with fixed seeds stored **exclusively** in the confidential coordinator key [ws5_unblinding_key.json](audit/ws5_unblinding_key.json) (never sent to reviewers).

### 5.2 Multi-Sheet Workbook Structure ([blinded_chinese_review.xlsx](audit/blinded_chinese_review.xlsx))

Generated via pure-Python stdlib OOXML (`39,032` bytes; all XML parts and relationships verified cleanly with `zipfile` + `xml.etree.ElementTree`, freeze panes, column widths, and Excel dropdown data validations):

| Sheet Name | Rows | Contents & Purpose | CSV Companion (UTF-8 BOM) |
|---|---:|---|---|
| **`1_Instructions`** | `10` | Hypothesis-free blinding statement, 7-tag POS and 6-tag SEM definitions, Classical-vs-Vernacular precedence rules, `0/1/2` polysemy uncertainty scale, and Sheets 3–4 scoring rubrics. | — |
| **`2_Blinded_Vocab_384`** | `384` | Randomized `V001`–`V384` characters with dropdown-validated columns: `primary_pos`, `secondary_pos`, `primary_sem`, `secondary_sem`, `english_gloss`, `pinyin_readings`, `classical_vs_vernacular`, `polysemy_uncertainty_0_2`, `notes`. | [blinded_vocab_384.csv](audit/blinded_vocab_384.csv) |
| **`3_Blinded_Translations_Idioms`** | `40` | Randomized `T001`–`T040` items covering all 20 manuscript idioms, 5 additional semantic pairs, representative controlled patching prompts (including tautologies & corrupt orders), exploratory prompts, and Fig. 11 Poem #27 for `natural_chinese_1_5`, `independent_english_translation`, `is_true_idiom`, and register scoring. | [blinded_translations_idioms.csv](audit/blinded_translations_idioms.csv) |
| **`4_S2T_Ambiguity_Check`** | `149` | Randomized `S001`–`S149` context-in-line excerpts from Song Ci, Huajianji, and Yuan Qu covering `云, 发, 里, 后, 只, 余, 几, 尽, 着, 复, 干, 面, 曲` for context-based Traditional character verification (blinded to Phase 6C's actual mapping). | — |
| **`5_Disagreement_Tracking`** | Template + formulas | Live Excel formulas (`COUNTA`, `COUNTIF`, `IF`) tracking completion progress, polysemy counts, exact match rates, and post-unblinding adjudication log. | — |

## 6. Step-by-Step Human Review & Post-Review Recalculation SOP

1. **Recruit Reviewer(s):** Engage 1–2 independent fluent Traditional Chinese linguists (ideally with training in Classical Chinese poetry / Song *ci* / Yuan *qu*). Send **ONLY** [blinded_chinese_review.xlsx](audit/blinded_chinese_review.xlsx) (or the two UTF-8 BOM CSVs + Sheet 1 instructions). **Never** share `PAPER_I_REPORT.md`, `LINGUISTIC_REVIEW.md`, `vocab_384_annotated.json`, or `ws5_unblinding_key.json`.
2. **Collect Completed Workbook(s):** Verify in Sheet `5_Disagreement_Tracking` that `Items Remaining = 0` for both POS and SEM (`384/384` complete). Save completed file(s) as e.g. `audit/completed_reviewer1.xlsx` (and optionally `audit/completed_reviewer2.xlsx`).
3. **Run Unblinding, IAA & Full Scientific Recalculation:**
   ```bash
   python3 \
     ./audit/ws5_recalculate_after_review.py \
     --vocab-review ./audit/completed_reviewer1.xlsx \
     --output ./audit/ws5_post_human_review_results.json
   ```
   *(Add `--reviewer2 audit/completed_reviewer2.xlsx` if two independent human reviewers completed the task, or `--translations-review` if separate CSVs were used.)*
4. **Outputs Produced Automatically by `ws5_recalculate_after_review.py`:**
   - **Inter-Annotator Agreement:** Exact match rate + 95% bootstrap CI, unweighted multi-class Cohen's $\kappa$ + 1,000× bootstrap 95% CI, macro-F1, per-class precision/recall/F1, confusion matrices, and full itemized disagreement tables (Existing vs. Reviewer 1, and Reviewer 1 vs. Reviewer 2 if provided).
   - **Re-Run of Phase 4 Linear Probes (V2 / H5):** Exact 5-fold stratified CV probes across all 7 spaces (raw + log-frequency residualized + 1,000× bootstrap 95% CIs + frequency-only & shuffled-label controls) on (a) all human-reviewed content characters, (b) human low-polysemy (`< 2`), and (c) human strictly clear (`== 0`).
   - **Re-Run of Phase 4 Idiom-Drift Correlations (V3 / H6):** All 8 Spearman & frequency-partial tests with BH-FDR $q$-values.
   - **Sheet 3 & Sheet 4 Summaries:** Human naturalness scores by prompt source, true-idiom breakdown, and empirical human-verified S→T conversion error rate on the external poetry excerpts.
   - **Gender, Pronoun & Kinship Re-Tabulation:** Re-computed strictly under human-reviewed labels and `兒`/`娘`/`君`/`子` disambiguations.
5. **Adjudication & Manuscript Integration:** Adjudicate remaining disagreements in Sheet `5_Disagreement_Tracking`, report both automated-audit and human-validated probe/IAA metrics transparently in the final manuscript revision, and only then close Limitation §7.2.

*(Verification note: `ws5_recalculate_after_review.py` has already been verified end-to-end via `--dry-run-with-automated-audit` writing to `/tmp/ws5_dry_run_test.json`, confirming clean `.xlsx`/`.csv` parsing, unblinding alignment, bootstrap Cohen's $\kappa$, and full Phase 4 recalculation without modifying any existing project files.)*
