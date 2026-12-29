# Complete 128-Dimensional Descriptor Atlas — Daughter (EIM-1)

This atlas documents the exact, machine-precision decoding of all **128 dimensions** of `descriptors` (`128 × 384`, `49,152` `float32` values). Note: the *numerical* matrix inversions below are exact, whereas all 96 English semantic tag labels in Section 3 are provisional post-hoc annotations pending independent blinded Chinese linguist review.

## 1. Exact Generative Formula

- **Block 1 (`dims 0..95`, Semantic & Grammatical Binary Ontology):**
  - Exact binary membership matrix $B \in \{0, 1\}^{96 \times 384}$ (`1,245` ones, `3.38%` density, `0` non-binary weights).
  - Each column $j$ with $m_j > 0$ active tags is L2-normalized to **exact norm `2.0`** (each active entry = $2 / \sqrt{m_j}$). Only token `1` (`＊`, unknown) has $m_1 = 0$ (all zeros).
  - Each row is globally mean-centered across all `384` tokens. Forward reconstruction matches the checkpoint to **`max_abs_err = 1.19e-07`** (`≤ 2` float32 ULPs; `22,027 / 36,864` exact bit matches).
- **Block 2 (`dims 96..127`, Mandarin Phonology, Tone & Non-Han Indicator):**
  - Exact 2-decimal feature matrix $R \in \mathbb{R}^{32 \times 384}$ over `25` discrete constants (rhyme primary = `1.00`, cross-rhyme weights `0.10–0.62`, initials/medials `-0.26..+0.41`, tones `0.20/0.26/0.32/1.00`, non-Han `1.00`).
  - Constructed over **`377` unique entries** (`376` Han characters + `1` shared non-Han prototype), row-centered across those `377` entries, column L2-normalized to **exact norm `0.5`**, replicated to all `8` non-Han tokens (`~ ＊ 。 \n ， ␣ ？ ！`), and globally row-centered across all `384` tokens.
  - Forward reconstruction matches the checkpoint to **`max_abs_err = 5.96e-08`** (`5,778 / 12,288` exact bit matches).

## 2. Structural Highlights

- **Strict subset hierarchies (`S_a ⊂ S_b`):** 6 pairs (`d1⊂d0`, `d2⊂d5`, `d3⊂d5`, `d6⊂d88`, `d15⊂d17`, `d16⊂d17`).
- **Semantic graph communities (Jaccard ≥ 0.10):** 12 communities (modularity = `0.665`).
- **Exact semantic twins (identical `0..95`):** 40 groups covering `99` characters (`25.8%` of vocabulary).
- **Exact full 128-d twins (`0.0` difference across all 128 dims):** 3 groups — `{~, 。, \n, ？, ！}`, `{，, ␣}`, and `{裏, 裡}`.
- **Tone accuracy vs. annotated Mandarin pinyin:** `375 / 376` exact match; the sole difference is heteronym **`重`** (encoded as `chóng` Tone 2 'again/repeat' rather than `zhòng` Tone 4 'heavy').
- **Human Chinese linguist review flags:** Dimensions marked `[REVIEW]` (dims `44, 46, 48, 83, 84, 88, 89, 94`) contain culturally idiosyncratic, mixed-register, or EIM-1-specific memberships that warrant independent fluent Chinese linguistic review.

## 3. Block 1 — All 96 Binary Semantic & Grammatical Dimensions (`dims 0..95`)

| Dim | n | ΔNLL (All) | ΔNLL (Punct) | In Energy | Out Energy | Interpretation | Exact Binary Members (sorted by corpus frequency) |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 9 | +0.0847 | +0.0592 | 0.080 | 0.047 | Punctuation, space & exclamative particles | `。~，\n？ 呀！啊` |
| 1 | 5 | +0.0365 | +0.0176 | 0.056 | 0.029 | Major clause/poem boundaries (~ 。 \n ？ ！) | `。~\n？！` |
| 2 | 3 | +0.0114 | +0.0003 | 0.033 | 0.014 | 1st-person pronouns (我 吾 自) | `我吾自` |
| 3 | 4 | +0.0129 | -0.0043 | 0.035 | 0.023 | 2nd-person pronouns & honorifics (你 妳 君 汝) | `你妳君汝` |
| 4 | 4 | +0.0002 | -0.0001 | 0.032 | 0.021 | 3rd-person / indefinite human pronouns (誰 人 她 他) | `誰人她他` |
| 5 | 11 | +0.0165 | -0.0090 | 0.047 | 0.026 | All personal pronouns & plural marker | `我你誰妳君們她汝吾自他` |
| 6 | 10 | +0.0006 | -0.0005 | 0.042 | 0.033 | Human roles, kinship & person nouns | `兒誰君人娘女姊童妹姐` |
| 7 | 9 | +0.0004 | -0.0014 | 0.052 | 0.042 | Feminine & child/diminutive persons | `兒妳她娘女姊童妹姐` |
| 8 | 9 | +0.0071 | -0.0004 | 0.043 | 0.038 | Youth, early stage & spring | `年兒春初青少小童妹` |
| 9 | 10 | +0.0024 | +0.0025 | 0.045 | 0.032 | Family, kinship, home & affection | `愛兒人同娘家親姊妹姐` |
| 10 | 14 | +0.0023 | +0.0003 | 0.061 | 0.043 | Love, beauty, warmth & emotional attachment | `愛春心好思喜歡疼念親戀美情吻` |
| 11 | 9 | +0.0029 | +0.0005 | 0.044 | 0.035 | Active desire, fondness & loving verbs | `愛想要好喜歡疼親戀` |
| 12 | 11 | +0.0018 | -0.0027 | 0.058 | 0.045 | Past time, anteriority & old/former | `還又昨過前已故曾舊先昔` |
| 13 | 10 | +0.0045 | +0.0022 | 0.041 | 0.022 | Future, anticipation, return & persistence | `來也還明等再願未後將` |
| 14 | 11 | +0.0033 | +0.0007 | 0.061 | 0.041 | Memory, longing, recognition & forgetting | `知見忘記想思念識尋憶懷` |
| 15 | 6 | +0.0063 | +0.0008 | 0.031 | 0.023 | Macro time units (year/month/age/season) | `年月歲昨世季` |
| 16 | 5 | -0.0002 | -0.0015 | 0.040 | 0.026 | Four seasons & season noun | `春冬秋夏季` |
| 17 | 19 | +0.0085 | -0.0086 | 0.067 | 0.053 | General temporal nouns (seasons, days, eras) | `年月時歲春今日昨天夜冬前秋世朝夏夕宵季` |
| 18 | 16 | +0.0036 | -0.0053 | 0.072 | 0.058 | Temporal reference points & time adverbs | `明今候日昨初早晚前間後當才方終昔` |
| 19 | 8 | +0.0010 | -0.0012 | 0.056 | 0.042 | Daytime, morning, sun & today | `明今日昨早天朝午` |
| 20 | 6 | +0.0037 | +0.0010 | 0.043 | 0.039 | Night, evening, moon & shadow | `月晚影夜夕宵` |
| 21 | 9 | +0.0019 | -0.0027 | 0.070 | 0.052 | Duration, lateness, aging & eternity | `昨晚長久後遲老永慢` |
| 22 | 11 | +0.0073 | +0.0003 | 0.045 | 0.045 | Cognition, knowledge, learning & belief | `得知見記想道識信能學覺` |
| 23 | 11 | +0.0021 | -0.0025 | 0.051 | 0.033 | Audition, sound, calling & perception | `聽聲見問音喚聞耳叫響覺` |
| 24 | 10 | +0.0038 | +0.0054 | 0.046 | 0.025 | Dialogue, inquiry, response & knowing | `聲知問說想道答喚聞信` |
| 25 | 14 | +0.0029 | +0.0012 | 0.064 | 0.054 | Speech acts, telling, calling & singing | `唱問說道答喚念叫言告訴話呼喊` |
| 26 | 13 | +0.0040 | -0.0048 | 0.070 | 0.048 | Music, song, poetry & musical instruments | `唱聲歌音喚樂聞曲詩戲響弦琴` |
| 27 | 8 | +0.0033 | -0.0015 | 0.048 | 0.036 | Vocalization & calling out | `唱歌說喚聞叫呼喊` |
| 28 | 13 | +0.0091 | -0.0055 | 0.071 | 0.059 | Writing, names, characters, letters & poetry | `記名字寫念句信詩頁言話紙漢` |
| 29 | 7 | +0.0021 | +0.0020 | 0.045 | 0.042 | Vision, gazing, illumination & meeting | `見看識望照逢眼` |
| 30 | 7 | +0.0009 | -0.0026 | 0.051 | 0.053 | Garments, silk, embroidery & wearing | `青衣絲穿戴袖繡` |
| 31 | 11 | +0.0010 | -0.0027 | 0.059 | 0.058 | Body parts, tears, soul & physical sensation | `心疼手身耳頭髮淚眼魂面` |
| 32 | 13 | +0.0034 | -0.0079 | 0.066 | 0.055 | Blossoms, petals, flora & springtime imagery | `花春枝落梨葉紅朵依荷桃香蝶` |
| 33 | 7 | +0.0019 | -0.0042 | 0.053 | 0.038 | Trees, branches, leaves, grass & wood | `枝梨葉桃樹木草` |
| 34 | 7 | +0.0009 | -0.0023 | 0.047 | 0.038 | Winter, cold, snow, frost & white | `白冬秋雪霜冷寒` |
| 35 | 7 | +0.0006 | -0.0009 | 0.061 | 0.050 | Water, river, tide, boat & bridge | `夜水流舟潮橋江` |
| 36 | 7 | +0.0019 | -0.0009 | 0.051 | 0.044 | Precipitation, falling drops, dust & tears | `落雨水雪滴塵淚` |
| 37 | 8 | +0.0025 | -0.0022 | 0.058 | 0.052 | Wind, air, clouds, smoke & light motion | `風輕雨雪雲吹飛煙` |
| 38 | 8 | +0.0009 | -0.0017 | 0.044 | 0.031 | Sky, stars, moon, Milky Way (漢) & celestial light | `月青天光雲星空漢` |
| 39 | 13 | +0.0031 | -0.0051 | 0.066 | 0.077 | Light sources, fire, lamps, stars & fireflies | `月明日白光星亮螢燈照珠盞火` |
| 40 | 10 | +0.0013 | -0.0046 | 0.060 | 0.055 | Colors, metals, jade & chromatic qualities | `青玉梨白紅金色華藍黃` |
| 41 | 10 | +0.0015 | -0.0014 | 0.052 | 0.053 | Earth, world, mountains, roads & wide space | `人天間世山塵方路江地` |
| 42 | 9 | +0.0009 | -0.0024 | 0.048 | 0.039 | Dream, sleep, waking, spirit & night thought | `夢見想夜願思醒睡魂` |
| 43 | 10 | +0.0025 | -0.0012 | 0.061 | 0.051 | Home, threshold, window, door & returning inside | `還裏歸裡家窗樹路門住` |
| 44 | 11 | +0.0010 | -0.0019 | 0.068 | 0.070 | Warmth, joy, wine, laughter, fire + 債/幸 [REVIEW] | `暖樂喜歡酒杯醉笑火債幸` |
| 45 | 8 | +0.0008 | -0.0003 | 0.044 | 0.041 | Sorrow, parting, falling, tears & shattering | `落秋疼離別淚碎逢` |
| 46 | 19 | +0.0056 | +0.0021 | 0.072 | 0.068 | Artifacts, crafted objects & poetic possessions | `歌字衣影酒金絲舟杯髮曲燈詩鈴珠價橋琴紙` |
| 47 | 20 | +0.0007 | -0.0054 | 0.073 | 0.079 | Core descriptive adjectives & qualities | `輕好多真暖長遠新小深冷寒美老清華直慢重幸` |
| 48 | 22 | +0.0149 | +0.0330 | 0.075 | 0.050 | High-cadence / pre-punctuation poetic motif cluster [REVIEW] | `來月花聲歌忘名候衣答音枝點盈雨暖梨白星返藍橋` |
| 49 | 16 | -0.0002 | +0.0022 | 0.082 | 0.064 | Transfer, giving, exchange & transitive actions | `還給喚買寫謝賣穿教寄告搬帶把換吻` |
| 50 | 13 | +0.0024 | -0.0008 | 0.070 | 0.055 | Waiting, longing, wishing, hoping & fearing | `得候想要等願念望待欲許期怕` |
| 51 | 12 | +0.0004 | -0.0050 | 0.067 | 0.034 | Togetherness, pairing, mutuality & separation | `也相與同兩親別共依和皆雙` |
| 52 | 10 | +0.0042 | -0.0022 | 0.043 | 0.027 | Arrival, departure, waiting & reunion | `來見去等歸到再後別逢` |
| 53 | 22 | +0.0047 | -0.0063 | 0.068 | 0.044 | Directed interpersonal & motion actions | `來聽問給候去等回到喚聞留看望走尋隨待叫返依行` |
| 54 | 20 | +0.0071 | -0.0061 | 0.078 | 0.060 | Spatial trajectory & movement verbs | `來還去過歸回到上落起留離走返飛出入至行搬` |
| 55 | 9 | +0.0035 | -0.0017 | 0.045 | 0.036 | Remaining, enduring, keeping & residing | `還在有記等願留餘住` |
| 56 | 7 | +0.0036 | -0.0134 | 0.051 | 0.037 | Change-of-state, growth, opening & completion | `了生開長起成學` |
| 57 | 9 | -0.0004 | +0.0004 | 0.053 | 0.040 | Value, commerce, repayment, surplus & debt (買賣價債) | `還買金餘賣夠價換債` |
| 58 | 17 | +0.0381 | +0.0014 | 0.120 | 0.089 | Numerals & quantitative determiners | `一千多每十幾兩萬少三次二百七四半雙` |
| 59 | 23 | +0.0161 | -0.0018 | 0.090 | 0.099 | Classifiers, measure words & countable units | `年月聲時歲日人天點夜個朵句次里片寸滴分刻輪遍盞` |
| 60 | 8 | +0.0010 | -0.0033 | 0.050 | 0.041 | Smallness, lightness, partiality & emptiness | `早輕點空少小微半` |
| 61 | 9 | +0.0009 | -0.0039 | 0.053 | 0.052 | Fullness, excess, exhaustion & sufficiency | `多盈盡空餘太滿完夠` |
| 62 | 10 | +0.0027 | -0.0003 | 0.065 | 0.049 | Universal quantifiers & totality | `都每亦同萬盡總所共皆` |
| 63 | 14 | +0.0154 | -0.0008 | 0.086 | 0.061 | Nominal/adverbial suffixes & expressive particles | `的也兒呀麼們啊樣啦然者子地兮` |
| 64 | 11 | +0.0080 | -0.0281 | 0.063 | 0.036 | Core structural, copula & grammatical function words | `的是在得有可之為以而地` |
| 65 | 7 | +0.0033 | +0.0002 | 0.054 | 0.041 | Conjunctions & additive coordinators | `也亦與同及而和` |
| 66 | 9 | +0.0135 | -0.0277 | 0.047 | 0.020 | Human/pronominal subjects & collective plurals | `我你妳人都們她他皆` |
| 67 | 23 | +0.0079 | -0.0026 | 0.084 | 0.048 | Aspectual, temporal & modal adverbs | `也還不又都再就真未已曾久更後只猶別依甚才將復先` |
| 68 | 11 | +0.0036 | -0.0047 | 0.058 | 0.033 | Repetition, recurrence & continuation (也還又再重) | `也還又回亦再更猶依復重` |
| 69 | 14 | +0.0205 | +0.0043 | 0.093 | 0.067 | Sentence-final & aspectual discourse particles | `的了嗎呀麼道呢啊著吧啦者嘛兮` |
| 70 | 8 | +0.0043 | +0.0018 | 0.064 | 0.051 | Modal & causative auxiliaries | `得要會可願能讓敢` |
| 71 | 7 | +0.0012 | -0.0012 | 0.055 | 0.041 | Negation, absence & prohibition | `不忘沒未無空別` |
| 72 | 11 | +0.0018 | +0.0072 | 0.084 | 0.055 | Degree & intensifier adverbs | `好多真更很最總深太越甚` |
| 73 | 12 | +0.0064 | +0.0061 | 0.084 | 0.059 | Interrogatives & question particles | `嗎誰麼何呢可為幾哪怎甚什` |
| 74 | 7 | +0.0015 | +0.0026 | 0.073 | 0.051 | Demonstratives, deictics & ordinals | `今昨這那此第哪` |
| 75 | 16 | +0.0095 | -0.0112 | 0.065 | 0.047 | Resultative & directional verb complements | `來了還在得去好過到著起下後成完住` |
| 76 | 16 | +0.0103 | -0.0036 | 0.084 | 0.081 | Spatial locatives & positional nouns | `時裏這那上前間中裡下後處頭里邊面` |
| 77 | 8 | +0.0053 | -0.0005 | 0.080 | 0.047 | Similatives, comparison & copula (是如像似若猶) | `是如為同像若似猶` |
| 78 | 17 | +0.0055 | +0.0053 | 0.082 | 0.070 | Prepositions, coverbs & relational markers | `在給去為與同以從隨當自於依將至和把` |
| 79 | 48 | +0.0084 | -0.0029 | 0.103 | 0.062 | Broad transitive & mental/affective verbs (n=48) | `愛聽唱夢在得知見忘問記給候想等答喚為聞思寫喜留疼念看識親望尋隨別戀信待叫讓醉原謝憶許教戴告怕帶吻` |
| 80 | 29 | +0.0060 | -0.0060 | 0.082 | 0.057 | Broad intransitive, motion & event verbs (n=29) | `愛來還唱忘生去開過歸回到落喚長寫走盡學醉返謝老笑醒完睡行逢` |
| 81 | 28 | +0.0173 | -0.0007 | 0.073 | 0.049 | Clause-taking cognitive & communicative verbs (n=28) | `愛聽唱夢是知見忘問記說給想要道答願聞寫念信學意叫讓教怕覺` |
| 82 | 9 | +0.0017 | +0.0014 | 0.053 | 0.038 | Expressive, creative & learning verbs (n=9) | `唱想要寫喜念學做教` |
| 83 | 25 | +0.0080 | +0.0034 | 0.069 | 0.045 | High-salience poetic/temporal frame tokens [REVIEW] | `愛年一月還夢是不春忘記明今昨初這那多雨再願冬秋夏昔` |
| 84 | 20 | +0.0096 | +0.0100 | 0.063 | 0.043 | High-frequency colloquial/deictic frame words [REVIEW] | `我你的也在時有裏妳初好們她著間中裡原邊他` |
| 85 | 15 | +0.0040 | -0.0047 | 0.067 | 0.058 | Classical / literary register words (之乎者也-style: 之兮汝吾侯) | `也誰君今何亦之未無猶汝吾侯昔兮` |
| 86 | 35 | +0.0068 | -0.0121 | 0.097 | 0.056 | Broad adverbial & clausal modifiers (n=35) | `愛來也還如不誰又去相晚亦再就願未已曾同更以只猶總別能待共自教才經重先終` |
| 87 | 5 | -0.0002 | -0.0012 | 0.033 | 0.038 | Acute melancholy: cold, old, lonely, painful tears (疼冷舊淚寂) | `疼冷舊淚寂` |
| 88 | 14 | +0.0010 | -0.0022 | 0.056 | 0.040 | Animate beings / persons + 貓 (cat) [REVIEW] | `兒誰君人她娘女吾姊子童妹姐貓` |
| 89 | 11 | +0.0017 | -0.0006 | 0.056 | 0.059 | Domestic / household objects & spaces + 貓 (cat) [REVIEW] | `衣家信燈窗路橋話門紙貓` |
| 90 | 31 | +0.0175 | +0.0045 | 0.092 | 0.057 | Abstract & poetic nouns (n=31) | `愛年月夢聲時歌歲名字生日心影音夜樂思句信意曲詩頁言價話情季魂債` |
| 91 | 34 | +0.0039 | -0.0105 | 0.082 | 0.091 | Concrete, tangible & natural-object nouns (n=34) | `花衣枝玉光手酒雲身空耳金絲舟頭杯髮燈蝶淚潮鈴樹弦珠煙木袖江地眼草琴面` |
| 92 | 21 | +0.0042 | -0.0035 | 0.080 | 0.052 | Natural phenomena, weather & seasons (n=21) | `月花春日風青天雨冬秋水光雪紅雲星霜山夏塵江` |
| 93 | 37 | +0.0030 | -0.0155 | 0.087 | 0.082 | Broad attributive adjectives & modifiers (n=37) | `明今昨初早輕青好晚多玉暖梨長白遠故紅新少金小深餘冷微寒滿老清舊香華藍寂碎黃` |
| 94 | 10 | +0.0170 | -0.0075 | 0.039 | 0.022 | Core EIM-1 lyric/identity constellation (我你愛月花夢兒歌春妳) [REVIEW] | `我你愛月花夢兒歌春妳` |
| 95 | 5 | +0.0006 | -0.0016 | 0.030 | 0.025 | Parting vs. staying (去歸留離別) | `去歸留離別` |

## 4. Block 2 — All 32 Phonological, Tonal & Non-Han Dimensions (`dims 96..127`)

| Dim | Sub-block | Raw Weights | ΔNLL (All) | ΔNLL (Line-Final) | In Energy | Interpretation | Primary / Sample Active Characters |
|---:|---|---|---:|---:|---:|---|---|
| 96 | `rhyme_final` | `0, 0.18, 0.22, 1` | -0.0020 | +0.0031 | 0.041 | Rhyme final: -a / -ia / -ua | `花嗎呀答那她啊吧下家啦哪髮夏華他` |
| 97 | `rhyme_final` | `0, 0.18, 0.6, 1` | +0.0025 | +0.0073 | 0.039 | Rhyme final: -e / -o / -uo (with 0.60 coupling to -er) | `我的了得歌說昨麼這何多過呢落可著` |
| 98 | `rhyme_final` | `0, 0.18, 0.2, 1` | +0.0023 | +0.0057 | 0.029 | Rhyme final: -ie / -üe | `也月夜葉寫雪別學越謝頁蝶覺皆姐` |
| 99 | `rhyme_final` | `0, 0.25, 0.26, 1` | +0.0021 | +0.0071 | 0.037 | Rhyme final: -i (palatal/high front) | `你一記裏妳衣亦梨起已裡幾喜以及離` |
| 100 | `rhyme_final` | `0, 0.4, 0.48, 1` | +0.0021 | +0.0061 | 0.043 | Rhyme final: -i (apical/retroflex zi/ci/si/zhi/chi/shi/ri) | `是知時字日枝之十思此只識似世絲次` |
| 101 | `rhyme_final` | `0, 0.35, 0.48, 1` | +0.0004 | +0.0005 | 0.028 | Rhyme final: -ü (yu/ju/qu/xu/nü/lü) | `去雨玉與女句餘於欲曲許` |
| 102 | `rhyme_final` | `0, 0.1, 0.2, 0.3, 1` | +0.0004 | +0.0010 | 0.037 | Rhyme final: -u | `如不初故無汝吾處出入樹珠復路訴木` |
| 103 | `rhyme_final` | `0, 1` | +0.0015 | +0.0103 | 0.031 | Rhyme final: -ai / -uai | `愛來還在開再白買待百太賣才戴懷帶` |
| 104 | `rhyme_final` | `0, 0.2, 0.25, 1` | +0.0003 | +0.0004 | 0.036 | Rhyme final: -ei / -ui | `歲誰給會歸回每沒未為水吹最隨杯醉` |
| 105 | `rhyme_final` | `0, 0.28, 0.35, 0.55, 1` | +0.0015 | +0.0016 | 0.036 | Rhyme final: -an / -uan | `晚喚暖歡看萬三山返然寒滿穿藍完慢` |
| 106 | `rhyme_final` | `0, 0.42, 1` | +0.0027 | +0.0056 | 0.035 | Rhyme final: -ian / -üan | `年見千天點願前間遠念戀原邊片言弦` |
| 107 | `rhyme_final` | `0, 0.45, 1` | +0.0011 | +0.0005 | 0.037 | Rhyme final: -en / -un | `春問人們真聞很身深怎寸甚塵什分門` |
| 108 | `rhyme_final` | `0, 0.28, 0.38, 0.55, 1` | +0.0010 | +0.0032 | 0.031 | Rhyme final: -in / -ün | `君今心音新親雲尋盡金信琴` |
| 109 | `rhyme_final` | `0, 1` | +0.0010 | +0.0004 | 0.037 | Rhyme final: -ang / -iang / -uang | `唱忘想相上長樣像光娘兩望亮當霜讓` |
| 110 | `rhyme_final` | `0, 0.5, 0.62, 1` | +0.0001 | +0.0020 | 0.028 | Rhyme final: -eng (coupled 0.62 to -ing, 0.50 to -ong) | `夢聲生風等曾更疼成能冷燈逢` |
| 111 | `rhyme_final` | `0, 0.62, 1` | +0.0014 | +0.0031 | 0.035 | Rhyme final: -ing (coupled 0.62 to -eng) | `聽名明輕青影盈星螢清醒鈴經行情幸` |
| 112 | `rhyme_final` | `0, 0.5, 1` | -0.0002 | +0.0012 | 0.023 | Rhyme final: -ong / -iong (coupled 0.50 to -eng) | `冬中同紅從空總共永童重終` |
| 113 | `rhyme_final` | `0, 1` | +0.0016 | +0.0033 | 0.031 | Rhyme final: -ao / -iao | `早要道好到少小叫朝老桃教笑照潮告` |
| 114 | `rhyme_final` | `0, 0.25, 1` | +0.0003 | +0.0007 | 0.035 | Rhyme final: -ou / -iu | `有又候都就秋久留流後手猶酒走舟頭` |
| 115 | `initial_medial` | `-0.26, 0, 0.36` | +0.0001 | -0.0003 | 0.022 | Initial place: Labial (+0.36 b/p/m/f) vs. Velar (-0.26 g/k/h) | `夢:0.36, 嗎:0.36, 不:0.36, 名:0.36, 明:0.36, 風:0.36, 麼:0.36, 們:0.36` |
| 116 | `initial_medial` | `0, 0.3` | +0.0013 | +0.0036 | 0.020 | Initial place: Coronal/Alveolar (+0.30) | `你:0.30, 的:0.30, 年:0.30, 聽:0.30, 唱:0.30, 夢:0.30, 嗎:0.30, 在:0.30` |
| 117 | `initial_medial` | `0, 0.24` | +0.0008 | +0.0006 | 0.014 | Initial manner: Fricative / Affricate / Sibilant (+0.24) | `唱:0.24, 是:0.24, 在:0.24, 聲:0.24, 知:0.24, 時:0.24, 見:0.24, 歲:0.24` |
| 118 | `initial_medial` | `0, 0.24` | +0.0002 | +0.0008 | 0.013 | Initial place: Retroflex (+0.24 zh/ch/sh/r) | `唱:0.24, 是:0.24, 聲:0.24, 如:0.24, 知:0.24, 時:0.24, 春:0.24, 說:0.24` |
| 119 | `initial_medial` | `0, 0.26, 0.41` | +0.0003 | +0.0018 | 0.019 | Initial manner: Nasal (+0.41 m/n) & Liquid (+0.26 l) | `你:0.41, 年:0.41, 夢:0.41, 嗎:0.41, 名:0.41, 妳:0.41, 明:0.41, 麼:0.41` |
| 120 | `initial_medial` | `0, 0.28` | +0.0002 | +0.0003 | 0.015 | Initial manner: Aspirated (+0.28 p/t/k/c/ch/q) | `聽:0.28, 唱:0.28, 春:0.28, 千:0.28, 初:0.28, 輕:0.28, 去:0.28, 青:0.28` |
| 121 | `initial_medial` | `0, 0.36` | +0.0012 | +0.0022 | 0.020 | Medial / Glide: Palatal -i- (+0.36) | `你:0.36, 也:0.36, 年:0.36, 一:0.36, 月:0.36, 聽:0.36, 呀:0.36, 見:0.36` |
| 122 | `initial_medial` | `0, 0.36` | +0.0023 | +0.0022 | 0.024 | Medial / Glide: Labiovelar -u- (+0.36) | `我:0.36, 月:0.36, 花:0.36, 如:0.36, 歲:0.36, 不:0.36, 春:0.36, 忘:0.36` |
| 123 | `tone` | `0, 0.32` | +0.0004 | +0.0043 | 0.023 | Tone feature: Píngshēng / Level tones (Tones 1 & 2, +0.32) | `來:0.32, 年:0.32, 一:0.32, 還:0.32, 聽:0.32, 花:0.32, 兒:0.32, 得:0.32` |
| 124 | `tone` | `0, 0.26` | +0.0017 | +0.0006 | 0.015 | Tone feature: High-start pitch (Tones 1 & 4, +0.26) | `愛:0.26, 一:0.26, 月:0.26, 聽:0.26, 唱:0.26, 花:0.26, 夢:0.26, 是:0.26` |
| 125 | `tone` | `0, 0.2` | +0.0012 | +0.0005 | 0.014 | Tone feature: Tone 1 & Tone 3 marker (+0.20; separates T1 from T2/T4) | `我:0.20, 你:0.20, 也:0.20, 一:0.20, 聽:0.20, 花:0.20, 聲:0.20, 知:0.20` |
| 126 | `tone` | `0, 1` | +0.0027 | +0.0209 | 0.020 | Tone feature: Neutral tone / qīngshēng (exact 12 particles, +1.00) | `的了嗎呀麼們呢啊著吧啦嘛` |
| 127 | `non_han` | `0, 1` | -0.0005 | -0.0109 | 0.020 | Non-Han / punctuation / control token indicator (exact 8 tokens, +1.00) | `。＊~，\n？ ！` |

## 5. Exact Semantic Twin Groups (Identical `0..95` Vectors, First 25 Groups)

| Group Characters | Shared Semantic Dims | Glosses |
|---|---|---|
| `千 十 百 三 二 四 七` | `[58]` | thousand; ten; hundred; three; two; four; seven |
| `個 寸 片 分 刻 輪 遍` | `[59]` | (classifier); inch; petal / slice; divide / part; moment / carve; wheel / round; everywhere / time |
| `~ 。 \n ？ ！` | `[0, 1]` | <start>; period .; newline; question ?; exclaim ! |
| `姊 娘 姐` | `[6, 7, 9, 88]` | older sister; mother / maiden; older sister |
| `已 曾 先` | `[12, 67, 86]` | already; once / ever; first / earlier |
| `遠 新 清` | `[47, 93]` | far / distant; new; clear / pure |
| `買 賣 換` | `[49, 57]` | buy; sell; exchange / trade |
| `很 最 越` | `[72]` | very; most; more and more |
| `像 似 若` | `[77]` | resemble / like; seem / like; if / as if |
| `，  ` | `[0]` | comma ,; space |
| `呀 啊` | `[0, 63, 69]` | ah! (part.); ah! (excl.) |
| `夕 宵` | `[17, 20]` | dusk / evening; night / midnight |
| `遲 永` | `[21]` | late / slow; forever |
| `喊 呼` | `[25, 27]` | shout / cry out; call / exhale |
| `頭 面` | `[31, 76, 91]` | head; face / surface |
| `手 身` | `[31, 91]` | hand; body / self |
| `葉 桃` | `[32, 33]` | leaf; peach blossom |
| `草 木` | `[33, 91]` | grass; wood / tree |
| `亮 螢` | `[39]` | bright / shine; firefly |
| `醒 睡` | `[42, 80]` | wake up; sleep |
| `裏 裡` | `[43, 76, 84]` | inside; inside (var.) |
| `窗 門` | `[43, 89]` | window; door / gate |
| `酒 杯` | `[44, 46, 91]` | wine; cup |
| `欲 期` | `[50]` | desire / about to; expect / date |
| `兩 雙` | `[51, 58]` | two / pair; pair / double |
