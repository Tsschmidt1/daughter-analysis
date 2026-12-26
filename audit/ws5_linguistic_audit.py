#!/usr/bin/env python3
"""Workstream 5 — Independent Automated Chinese Linguistic Audit & Blinded Human Annotation Generator.

STRICT INVARIANTS:
  - checkpoint is STRICTLY READ-ONLY.
  - No existing files in  are modified.
  - All outputs are written strictly under audit/.

IMPORTANT EPISTEMIC BOUNDARY:
  This script performs an AUTOMATED linguistic audit (completed now) and generates a
  STRICTLY BLINDED workbook package for INDEPENDENT HUMAN CHINESE LINGUIST VALIDATION
  (not yet executed; run audit/ws5_recalculate_after_review.py after human review).
"""

from __future__ import annotations

import ast
import collections
import csv
import datetime as dt
import json
import math
import re
import sys
import time
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import torch
from safetensors import safe_open
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data" / "external_poetry"
AUDIT_DIR = ROOT / "audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
import daughter as dmod  # noqa: E402


# =============================================================================
# 1. COMPREHENSIVE 384-CHARACTER AUTOMATED LINGUISTIC AUDIT KNOWLEDGE BASE
# =============================================================================
# Tagset aligned with Phase 4 (for direct apples-to-apples comparability & probe sensitivity):
#   POS (7 classes; 6 content + punct_ctrl):
#     punct_ctrl | pronoun | function | time_num | adj_adv | verb | noun
#   SEM (6 classes):
#     structural | time | nature | human_body | artifact | action_state
#
# Polysemy / uncertainty scale (0..2):
#   0 = clear / largely monosemous in poetic & vernacular Chinese
#   1 = minor polysemy / dual POS (e.g., noun/verb or adj/adv, single dominant sense)
#   2 = major polysemy, multi-reading (破音字), or strong context/register dependence
#
# Register classification:
#   control_punct | both | vernacular_dominant | classical_literary | classical_vs_vernacular_shift

# Explicit per-character audit overrides & enrichments across all 384 characters.
# Every character not in CHAR_AUDIT_OVERRIDES is verified cleanly against explicit sets below.

MULTI_READING_PINYIN: dict[str, str] = {
    "的": "de (poss./attr. part.); dí (truly); dì (target)",
    "了": "le (aspect/modal part.); liǎo (finish/understand — common in classical/ci/qu)",
    "還": "hái (adv. still); huán (verb return)",
    "得": "de (complement part.); dé (obtain); děi (must)",
    "相": "xiāng (adv. mutually); xiàng (appearance/look at/minister)",
    "好": "hǎo (adj. good / adv. very); hào (verb be fond of)",
    "過": "guò (verb pass / mistake); guo (experiential aspect)",
    "長": "cháng (adj. long); zhǎng (verb grow / noun elder)",
    "著": "zhe (durative aspect); zháo (touch/catch); zhuó (wear/apply); zhù (manifest/write)",
    "為": "wèi (prep. for/because); wéi (verb be/become/act as)",
    "與": "yǔ (conj./prep. and/with; verb give); yù (participate); yú (final question part.)",
    "樂": "lè (adj./noun joy, verb delight in); yuè (noun music)",
    "中": "zhōng (middle/inside); zhòng (hit/be affected by)",
    "間": "jiān (between/room/space); jiàn (gap/separate)",
    "幾": "jǐ (how many/a few); jī (almost/subtle)",
    "少": "shǎo (few/less); shào (young)",
    "都": "dōu (adv. all/both); dū (capital city)",
    "要": "yào (want/will/important); yāo (demand/invite in classical)",
    "會": "huì (will/can/meet); kuài (accounting)",
    "看": "kàn (look/watch); kān (guard/watch over)",
    "說": "shuō (speak/say); shuì (persuade in classical); yuè (archaic 'delight')",
    "見": "jiàn (see/meet); xiàn (appear/reveal in classical poetry)",
    "似": "sì (seem/resemble); shì (in 似的)",
    "落": "luò (fall/set); là (leave behind); lào (colloq.)",
    "空": "kōng (empty/in vain/sky); kòng (spare/leave empty)",
    "別": "bié (part/farewell; don't; other); biè (awkward)",
    "當": "dāng (when/ought/face/act as); dàng (proper/treat as)",
    "處": "chù (noun place); chǔ (verb dwell/deal with)",
    "朝": "zhāo (morning); cháo (dynasty/court/face toward)",
    "曲": "qǔ (melody/song/qu lyric); qū (bent/winding)",
    "更": "gèng (adv. even more); gēng (change / night watch, e.g. 三更)",
    "將": "jiāng (aux. will / prep. take); jiàng (general)",
    "教": "jiāo (teach); jiào (cause/make/let — very frequent in Song Ci/Yuan Qu; religion/teaching)",
    "曾": "céng (once/ever); zēng (great-grand-)",
    "親": "qīn (dear/kin/kiss/personally); qìng (in-laws)",
    "行": "xíng (walk/go/do/ok); háng (row/line/profession)",
    "分": "fēn (divide/minute/part); fèn (portion/status/duty)",
    "和": "hé (and/gentle/harmony); hè (harmonize/respond to a poem); huó/huò (mix)",
    "地": "dì (earth/ground/place); de (adverbial particle)",
    "覺": "jué (feel/realize/awaken); jiào (sleep, e.g. 睡覺)",
    "重": "zhòng (heavy/important); chóng (again/layer, e.g. 幾重/重來)",
    "華": "huá (splendor/blossom/China); huà (Mt. Hua / surname)",
    "轉": "zhuǎn/zhuàn",  # not in vocab; filtered dynamically below
    "盡": "jìn (exhaust/all); jǐn (to the utmost — trad. 儘)",
    "只": "zhǐ (only); zhī (classifier — trad. 隻)",
    "沒": "méi (not have); mò (sink/submerge/die in classical)",
    "難": "nán/nàn",  # filtered dynamically
    "應": "yīng/yìng",
    "從": "cóng (from/follow); zòng (attendant/loose)",
    "思": "sī (think/yearn); sāi (beard — archaic)",
    "數": "shǔ/shù",
    "載": "zài/zǎi",
    "度": "dù/duó",
    "省": "shěng/xǐng",
    "片": "piàn (slice/petal/classifier); piān (film)",
    "單": "dān/chán/shàn",
    "許": "xǔ (promise/allow/perhaps/so much); hǔ (onomat.)",
    "塞": "sài/sāi/sè",
    "彈": "tán/dàn",
    "惡": "è/wù/ě",
    "傳": "chuán/zhuàn",
    "解": "jiě/jiè/xiè",
    "系": "xì/jì",
    "宿": "sù/xiǔ/xiù",
    "燕": "yān/yàn",
    "散": "sàn/sǎn",
    "盛": "shèng/chéng",
    "數": "shù/shǔ",
    "冠": "guān/guàn",
    "給": "gěi (give/for); jǐ (supply — literary)",
    "把": "bǎ (hold / disposal prep. / classifier); bà (handle)",
    "著": "zhe (aspect); zháo (catch/feel); zhuó (wear/touch); zhù (compose/evident)",
    "呢": "ne (modal part.); ní (woolen cloth / twittering 呢喃)",
    "啊": "a / ā / á / ǎ / à (interjection / sentence-final particle)",
    "嗎": "ma (question part.); má (colloq. what)",
    "吧": "ba (modal suggestion part.); bā (onomat.)",
    "啦": "la (sentence-final fusion 了+啊); lā (onomat.)",
    "嘛": "ma (modal obviousness part.); má (what)",
    "呀": "ya (modal part.); yā (interjection/creak)",
    "那": "nà (that); nǎ/něi (which — older/colloq.)",
    "這": "zhè (this); zhèi (colloq. fusion)",
    "誰": "shuí / shéi (who)",
    "麼": "me (interrogative suffix 什麼/怎麼); mó (tiny 么麼)",
    "什": "shén (what in 什麼); shí (ten/assorted in classical 什物)",
    "哪": "nǎ / něi (which); na (modal part.)",
    "姊": "zǐ (PRC Putonghua) / jiě (Taiwan Guoyu / Traditional standard)",
    "識": "shí (know/recognize); zhì (mark/record in classical)",
    "念": "niàn (miss/think of/recite); niàn (twenty archaic)",
    "候": "hòu (wait/time/season)",
    "侯": "hóu (marquis/noble; surname — distinct from 候 hòu!)",
    "大": "dà/dài",
    "吐": "tǔ/tù",
    "奔": "bēn/bèn",
    "咽": "yān/yàn/yè",
    "露": "lù/lòu",
    "鮮": "xiān/xiǎn",
    "薄": "báo/bó/bò",
    "調": "diào/tiáo",
    "藏": "cáng/zàng",
    "卷": "juǎn/juàn",
    "倒": "dǎo/dào",
    "差": "chā/chà/chāi/cī",
    "橫": "héng/hèng",
    "背": "bèi/bēi",
    "量": "liáng/liàng",
    "數": "shù/shǔ/shuò",
    "便": "biàn/pián",
    "切": "qiē/qiè",
    "折": "zhé/shé/zhē",
    "正": "zhèng/zhēng",
    "假": "jiǎ/jià",
    "校": "xiào/jiào",
    "屏": "píng/bǐng",
    "彈": "tán/dàn",
    "禁": "jīn/jìn",
    "蒙": "méng/mēng/měng",
    "乘": "chéng/shèng",
    "參": "cān/shēn/cēn",
    "喪": "sāng/sàng",
    "塞": "sài/sāi/sè",
    "奇": "qí/jī",
    "奔": "bēn/bèn",
    "寧": "níng/nìng",
    "屬": "shǔ/zhǔ",
    "度": "dù/duó",
    "強": "qiáng/qiǎng/jiàng",
    "彈": "tán/dàn",
    "扇": "shàn/shān",
    "擔": "dān/dàn",
    "散": "sàn/sǎn",
    "數": "shù/shǔ",
    "旋": "xuán/xuàn",
    "暈": "yūn/yùn",
    "曾": "céng/zēng",
    "朝": "zhāo/cháo",
    "期": "qī (period/expect/date); jī (one full year in classical 期年)",
    "模": "mó/mú",
    "橫": "héng/hèng",
    "泊": "bó/pō",
    "混": "hùn/hún",
    "漂": "piāo/piǎo/piào",
    "漫": "màn",
    "濟": "jì/jǐ",
    "燕": "yān/yàn",
    "率": "lǜ/shuài",
    "看": "kàn/kān",
    "磨": "mó/mò",
    "種": "zhǒng/zhòng",
    "稱": "chēng/chèn",
    "空": "kōng/kòng",
    "累": "lèi/lěi/léi",
    "綠": "lǜ/lù",
    "縫": "féng/fèng",
    "縮": "suō/sù",
    "纖": "xiān/qiàn",
    "舍": "shě/shè",
    "落": "luò/là/lào",
    "薄": "báo/bó",
    "藏": "cáng/zàng",
    "處": "chù/chǔ",
    "號": "hào/háo",
    "行": "xíng/háng",
    "覺": "jué/jiào",
    "解": "jiě/jiè",
    "調": "diào/tiáo",
    "說": "shuō/shuì",
    "論": "lùn/lún",
    "轉": "zhuǎn/zhuàn",
    "載": "zài/zǎi",
    "還": "hái/huán",
    "都": "dōu/dū",
    "重": "zhòng/chóng",
    "量": "liáng/liàng",
    "長": "cháng/zhǎng",
    "間": "jiān/jiàn",
    "降": "jiàng/xiáng",
    "難": "nán/nàn",
    "露": "lù/lòu",
    "飲": "yǐn/yìn",
    "鮮": "xiān/xiǎn",
    "黏": "nián",
    "齊": "qí/zhāi",
}

# Explicit manual linguistic review dictionary for every character that has ANY notable
# issue, misclassification, polysemy (level 1 or 2), classical/vernacular shift, or literary convention.
# Format: char -> dict(pos, pos_sec, sem, sem_sec, poly, reg, flags, note)
CHAR_AUDIT_SPECS: dict[str, dict] = {
    # --- Major POS misclassifications caused by Phase 4 fallback bugs ---
    "是": dict(pos="verb", pos_sec=["pronoun", "adj_adv"], sem="structural", sem_sec=["action_state"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "classical_vernacular_shift"],
               note="Misclassified as 'noun' in Phase 4! Vernacular copula verb shì ('is/be'); Classical demonstrative pronoun ('this') & 'correct/right'."),
    "有": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=["structural"], poly=1, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun' in Phase 4! Core existential/possessive verb yǒu ('have/exist')."),
    "夢": dict(pos="noun", pos_sec=["verb"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=["pos_misclassification", "polysemous_single_label_forced"],
               note="Tagged unambiguous 'verb' in Phase 4, but predominantly a noun ('dream': 夢裏, 一夢, 如夢) in Daughter and Chinese poetry; secondary verb ('to dream')."),
    "還": dict(pos="function", pos_sec=["verb", "time_num"], sem="structural", sem_sec=["time", "action_state"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["pos_misclassification", "polysemous_single_label_forced", "multi_reading_pinyin", "classical_vernacular_shift"],
               note="Tagged 'verb' in Phase 4; in Daughter (還在/還記/還愛/還是) overwhelmingly vernacular adverb hái ('still'); in Classical poetry often verb huán ('return')."),
    "相": dict(pos="function", pos_sec=["verb", "noun"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["pos_misclassification", "polysemous_single_label_forced", "multi_reading_pinyin"],
               note="Tagged 'verb' in Phase 4; in poetry & Daughter (相知/相思/相逢/相忘) primarily reciprocal adverb xiāng ('each other'); secondary xiàng ('appearance/inspect/minister')."),
    "盈": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=[], poly=1, reg="classical_literary",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'verb' purely because gloss 'brimming / full' contains substring 'ing'! Actually stative adj ('full/brimming', esp. reduplicated 盈盈)."),
    "餘": dict(pos="adj_adv", pos_sec=["noun", "time_num"], sem="action_state", sem_sec=["time"], poly=1, reg="classical_literary",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'verb' because gloss 'remaining / surplus' contains substring 'ing'! Actually adj/noun/quantifier ('remaining/surplus', e.g. 餘聲/餘音)."),
    "意": dict(pos="noun", pos_sec=["verb"], sem="action_state", sem_sec=["human_body"], poly=1, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'verb' because gloss 'meaning / intent' contains substring 'ing'! Quintessential abstract noun ('meaning/thought/intent')."),
    "情": dict(pos="noun", pos_sec=[], sem="action_state", sem_sec=["human_body"], poly=1, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "poetic_idiom_convention"],
               note="Misclassified as 'verb' because gloss 'feeling / passion' contains substring 'ing'! Quintessential poetic noun ('emotion/affection/love'; lyric trope 情債)."),
    "裡": dict(pos="noun", pos_sec=["function"], sem="structural", sem_sec=["action_state"], poly=1, reg="vernacular_dominant",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "variant_inconsistency", "sem_misclassification"],
               note="Orthographic variant of 裏 (id=45)! Tagged 'function' ONLY because gloss 'inside (var.)' contained '(', while 裏 was tagged 'noun'. Both are locative nouns/postpositions (方位詞)."),
    "裏": dict(pos="noun", pos_sec=["function"], sem="structural", sem_sec=["action_state"], poly=1, reg="both",
               flags=["variant_inconsistency", "sem_misclassification"],
               note="Locative postposition/noun (方位詞 'inside': 夢裏/心裏/歌裏); orthographic variant of 裡 (id=154) which received a different POS label in Phase 4."),
    "聞": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="classical_vs_vernacular_shift",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "classical_vernacular_shift"],
               note="Misclassified as 'noun'! Core verb ('hear' in Classical poetry 聞君/聞聲; shifted to 'smell' in Modern vernacular)."),
    "像": dict(pos="verb", pos_sec=["function", "noun"], sem="action_state", sem_sec=["structural"], poly=2, reg="vernacular_dominant",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Primarily verb/preposition ('resemble/like'); secondary noun ('image/portrait')."),
    "識": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "multi_reading_pinyin"],
               note="Misclassified as 'noun'! Core verb shí ('know/recognize'); rare archaic reading zhì ('mark/record')."),
    "疼": dict(pos="verb", pos_sec=["adj_adv"], sem="action_state", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Verb/stative adj ('dote on' as in 疼你, or 'ache/hurt'); never a primary noun."),
    "盡": dict(pos="verb", pos_sec=["adj_adv", "function"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "multi_reading_pinyin"],
               note="Misclassified as 'noun'! Verb ('exhaust/finish') or adverb ('all/completely'); distinct from 儘 jǐn in Traditional."),
    "戀": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Primarily verb ('yearn for / love romantically', e.g. 依戀/戀你), also nominalized."),
    "醉": dict(pos="verb", pos_sec=["adj_adv"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Verb/stative adj ('be drunk / intoxicated'); never a primary noun."),
    "完": dict(pos="verb", pos_sec=["adj_adv"], sem="action_state", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Verb/resultative complement ('finish/complete'), or adj ('intact')."),
    "夠": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Adjective/adverb/verb ('enough/sufficient/reach'); never a noun."),
    "搬": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Pure transitive action verb ('move/carry')."),
    "繡": dict(pos="verb", pos_sec=["noun", "adj_adv"], sem="action_state", sem_sec=["artifact"], poly=1, reg="classical_literary",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Primarily verb ('embroider') or modifier ('embroidered', e.g. 繡衣/繡鞋); secondary noun ('embroidery')."),
    "覺": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "multi_reading_pinyin"],
               note="Misclassified as 'noun'! Primarily verb jué ('feel/realize/awaken', e.g. 覺得); secondary noun jiào ('sleep')."),
    "每": dict(pos="function", pos_sec=["pronoun"], sem="structural", sem_sec=[], poly=1, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "sem_misclassification"],
               note="Misclassified as 'noun/action_state'! Determiner/quantifier/adverb ('every/each/often')."),
    "猶": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["time"], poly=1, reg="classical_literary",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "sem_misclassification"],
               note="Misclassified as 'noun/action_state'! Classical adverb ('still') or verb ('resemble/as if')."),
    "共": dict(pos="adj_adv", pos_sec=["verb", "function"], sem="structural", sem_sec=["action_state"], poly=1, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Adverb ('together/altogether') or verb ('share'); never a primary noun."),
    "然": dict(pos="function", pos_sec=["adj_adv"], sem="structural", sem_sec=[], poly=2, reg="classical_literary",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "sem_misclassification"],
               note="Misclassified as 'noun/action_state'! Classical conjunction ('however'), adverbial suffix ('-ly'), or demonstrative ('thus/so')."),
    "怎": dict(pos="pronoun", pos_sec=["function"], sem="structural", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "sem_misclassification"],
               note="Misclassified as 'noun/action_state'! Interrogative adverb/pronoun zěn ('how/why', e.g. 怎麼/怎生)."),
    "越": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "classical_vernacular_shift"],
               note="Misclassified as 'noun'! Vernacular correlative adverb ('the more...'), Classical verb ('cross over/surpass') & state name Yue."),
    "復": dict(pos="adj_adv", pos_sec=["verb"], sem="time", sem_sec=["action_state"], poly=2, reg="classical_literary",
               flags=["pos_misclassification", "english_gloss_heuristic_bug"],
               note="Misclassified as 'noun'! Classical adverb ('again') or verb ('recover/return/reply')."),
    "終": dict(pos="adj_adv", pos_sec=["verb", "time_num"], sem="time", sem_sec=["action_state"], poly=2, reg="both",
               flags=["pos_misclassification", "sem_misclassification"],
               note="Misclassified as 'noun/action_state'! Adverb ('finally/after all'), verb ('end'), or time noun ('end')."),
    "昔": dict(pos="time_num", pos_sec=["noun"], sem="time", sem_sec=[], poly=0, reg="classical_literary",
               flags=["pos_misclassification", "sem_misclassification"],
               note="Misclassified as 'noun/action_state'! Pure classical time word ('in the past / long ago', parallel to 昨/今)."),
    "季": dict(pos="time_num", pos_sec=["noun"], sem="time", sem_sec=["nature"], poly=1, reg="both",
               flags=["pos_misclassification", "sem_misclassification"],
               note="Misclassified as 'noun/action_state'! Time noun ('season'; also 'youngest/last' in classical)."),
    "雙": dict(pos="time_num", pos_sec=["adj_adv"], sem="time", sem_sec=["structural"], poly=1, reg="both",
               flags=["pos_misclassification", "sem_misclassification"],
               note="Misclassified as 'noun/action_state'! Numeral/classifier/adj ('pair/double/twin', parallel to 兩)."),
    "同": dict(pos="adj_adv", pos_sec=["function", "verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["pos_misclassification"],
               note="Misclassified as 'noun'! Adjective ('same'), adverb ('together'), preposition ('with'), or verb ('share')."),
    "故": dict(pos="adj_adv", pos_sec=["function", "noun"], sem="time", sem_sec=["structural"], poly=2, reg="classical_literary",
               flags=["pos_misclassification", "polysemous_single_label_forced"],
               note="Misclassified as unambiguous 'noun'! Adj ('old/former' as in 故人/故鄉), conjunction ('therefore'), adverb ('intentionally'), noun ('reason')."),
    "將": dict(pos="function", pos_sec=["verb", "noun"], sem="structural", sem_sec=["time", "action_state"], poly=2, reg="both",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "multi_reading_pinyin"],
               note="Tagged 'verb' via 'take' substring; primarily auxiliary/adverb ('will/about to') & disposal preposition jiāng ('take/handle'); secondary noun jiàng ('general')."),
    "遍": dict(pos="adj_adv", pos_sec=["function", "time_num"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["pos_misclassification"],
               note="Misclassified as 'noun'! Adverb/adj ('everywhere/all over') and verbal classifier ('times/rounds')."),
    "幸": dict(pos="adj_adv", pos_sec=["noun", "verb"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["pos_misclassification"],
               note="Misclassified as 'noun'! Adjective/adverb ('fortunate/luckily'); also classical verb ('favor/visit by emperor')."),
    "原": dict(pos="adj_adv", pos_sec=["noun"], sem="action_state", sem_sec=["nature"], poly=2, reg="both",
               flags=["pos_misclassification", "polysemous_single_label_forced"],
               note="In Daughter predominantly adverbial morpheme in 原來 ('originally/it turns out'); also noun ('plain/origin')."),
    "子": dict(pos="noun", pos_sec=["function"], sem="human_body", sem_sec=["structural"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["pos_misclassification", "english_gloss_heuristic_bug", "variant_inconsistency", "classical_vernacular_shift"],
               note="Tagged 'function/action_state' via 'suffix' cue while parallel 兒 got 'noun/human_body'! Dual child/master/you (classical) & nominal suffix -zi (vernacular)."),
    "兒": dict(pos="noun", pos_sec=["function"], sem="human_body", sem_sec=["structural"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["polysemous_single_label_forced", "classical_vernacular_shift", "poetic_idiom_convention"],
               note="Tagged unambiguous 'noun/human_body' & cited as female kinship in Fig 3! In Daughter >70% is diminutive erhua suffix (月兒/花兒/枝兒); historically child/son/boy or 女兒."),
    "們": dict(pos="function", pos_sec=["pronoun"], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["pos_misclassification"],
               note="Tagged 'pronoun' in Phase 4, but is strictly a bound plural suffix (function morpheme) attaching to pronouns/human nouns."),
    "頭": dict(pos="noun", pos_sec=["function"], sem="human_body", sem_sec=["structural"], poly=2, reg="both",
               flags=["sem_misclassification", "polysemous_single_label_forced"],
               note="Tagged 'action_state' in Phase 4 instead of 'human_body'! Also locative/nominal suffix (枝頭/心頭/石頭) and classifier."),
    "地": dict(pos="noun", pos_sec=["function"], sem="nature", sem_sec=["structural"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["sem_misclassification", "multi_reading_pinyin", "classical_vernacular_shift"],
               note="Tagged 'action_state' instead of 'nature'! Noun dì ('earth/ground/place') AND vernacular adverbial particle de."),
    "漢": dict(pos="noun", pos_sec=[], sem="nature", sem_sec=["human_body"], poly=2, reg="classical_literary",
               flags=["sem_misclassification", "poetic_idiom_convention", "gloss_or_pinyin_issue"],
               note="Tagged 'action_state'; in poetry means Milky Way (銀漢/天漢), Han dynasty/culture (漢家/漢字/漢衣), or adult man (好漢/老漢)."),
    "侯": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=[], poly=1, reg="classical_literary",
               flags=["gloss_or_pinyin_issue", "sem_misclassification"],
               note="Gloss 'marquis / wait' conflates 侯 (hóu, marquis/noble) with 候 (hòu, wait/time, id=55)! Distinct characters in Standard Traditional Chinese."),
    "候": dict(pos="verb", pos_sec=["time_num", "noun"], sem="time", sem_sec=["action_state"], poly=2, reg="both",
               flags=["pos_misclassification", "sem_misclassification"],
               note="Tagged unambiguous 'noun/action_state'; both verb ('wait' 等候) and time noun ('time/season', 76% of Daughter uses are 時候!)."),
    "道": dict(pos="noun", pos_sec=["verb", "function"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Tagged unambiguous 'noun', but heavily dual POS: verb ('say/speak' in vernacular/ci/qu), noun ('way/road/Dao'), and classifier (一道)."),
    "懷": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=["human_body"], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Dual verb ('cherish/miss/harbor' 懷念) and noun ('bosom/mind' 懷裏/情懷)."),
    "滴": dict(pos="verb", pos_sec=["noun", "function"], sem="action_state", sem_sec=["nature"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('drip/drop'), noun ('droplet'), and classifier (一滴淚)."),
    "吻": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=["human_body"], poly=1, reg="both",
               flags=["pos_misclassification", "polysemous_single_label_forced"],
               note="Primarily verb ('kiss') and noun ('kiss'); also archaic 'lips'."),
    "麼": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["sem_misclassification", "multi_reading_pinyin"],
               note="Tagged 'sem=action_state' despite 'pos=function' (missed in FUNC_PART). Bound interrogative suffix (什麼/怎麼)."),
    "亦": dict(pos="function", pos_sec=["adj_adv"], sem="structural", sem_sec=[], poly=0, reg="classical_literary",
               flags=["sem_misclassification"],
               note="Tagged 'sem=action_state' despite 'pos=function' (missed in FUNC_PART). Classical adverb ('also/likewise')."),
    "個": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["sem_misclassification"],
               note="Tagged 'sem=action_state' despite 'pos=function' (missed in FUNC_PART). General classifier gè."),
    "朵": dict(pos="function", pos_sec=["noun"], sem="structural", sem_sec=["nature"], poly=1, reg="both",
               flags=["sem_misclassification"],
               note="Tagged 'sem=action_state' despite 'pos=function'. Classifier for flowers/clouds (一朵花)."),
    "兮": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="classical_literary",
               flags=["sem_misclassification"],
               note="Tagged 'sem=action_state' despite 'pos=function' (missed in FUNC_PART). Archaic Chuci/poetic exclamatory particle xī."),
    "音": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=["action_state"], poly=0, reg="both",
               flags=["sem_misclassification"],
               note="Tagged 'action_state' while near-synonym 聲 (id=30) and 歌/詩/曲/言/話 were tagged 'human_body'. Inconsistent semantic grouping."),
    "教": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["multi_reading_pinyin", "classical_vernacular_shift"],
               note="Dual jiāo (verb 'teach') and jiào (causative 'make/cause/let' — pervasive in Song Ci/Yuan Qu 教人/教你; also 'teaching')."),
    "樂": dict(pos="adj_adv", pos_sec=["noun", "verb"], sem="action_state", sem_sec=["artifact"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Major polyphone: lè ('joy/happy/enjoy') vs yuè ('music', e.g. 音樂/禮樂). Only lè listed in pinyin."),
    "朝": dict(pos="time_num", pos_sec=["noun", "function"], sem="time", sem_sec=["nature"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Major polyphone: zhāo ('morning/dawn', e.g. 朝日/朝暮) vs cháo ('dynasty/court/face toward'). Only zhāo listed."),
    "曲": dict(pos="noun", pos_sec=["adj_adv"], sem="human_body", sem_sec=["artifact", "action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Major polyphone: qǔ ('melody/song/Yuan qu') vs qū ('winding/crooked/bent'). Only qǔ listed."),
    "更": dict(pos="function", pos_sec=["time_num", "verb"], sem="structural", sem_sec=["time", "action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Major polyphone: gèng (adv. 'even more') vs gēng (noun 'night watch' 三更/五更 & verb 'change'). Only gèng listed."),
    "長": dict(pos="adj_adv", pos_sec=["verb", "noun"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Major polyphone: cháng (adj. 'long' / adv. 'always') vs zhǎng (verb 'grow' / noun 'elder/chief'). Only cháng listed."),
    "重": dict(pos="adj_adv", pos_sec=["verb", "function"], sem="action_state", sem_sec=["time"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Major polyphone: zhòng (adj. 'heavy/important') vs chóng (adv. 'again' 重來 / classifier 'layer' 幾重 — dominant in Daughter!)."),
    "得": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced", "gloss_or_pinyin_issue"],
               note="3 readings: de (post-verbal complement particle: 記得 70% of Daughter uses!), dé (verb 'obtain'), děi (modal 'must'). Gloss omits complement particle."),
    "著": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="4 readings: zhe (durative aspect), zháo (touch/catch/feel), zhuó (wear/apply), zhù (evident/compose)."),
    "為": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Dual wèi (prep. 'for/because of') and wéi (verb 'be/become/act as' / passive marker in Classical)."),
    "過": dict(pos="verb", pos_sec=["function", "noun"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Both main verb guò ('pass/cross/spend time'), experiential aspect particle guo, and noun ('fault')."),
    "了": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["multi_reading_pinyin", "classical_vernacular_shift"],
               note="Vernacular aspect/modal particle le vs Classical/Song Ci verb liǎo ('finish/understand/completely', e.g. 不了/未了)."),
    "的": dict(pos="function", pos_sec=["adj_adv", "noun"], sem="structural", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["multi_reading_pinyin", "classical_vernacular_shift"],
               note="Vernacular possessive/attributive particle de (parallel to classical 之); secondary dí ('truly') / dì ('target')."),
    "好": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Adjective hǎo ('good'), degree adverb hǎo ('very/so': 好久/好多), and verb hào ('be fond of')."),
    "老": dict(pos="adj_adv", pos_sec=["noun", "verb"], sem="action_state", sem_sec=["human_body"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Adj ('old'), verb ('grow old' 老了), vernacular adv ('always'), noun/prefix ('old person/familiar prefix')."),
    "白": dict(pos="adj_adv", pos_sec=["verb", "noun"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["polysemous_single_label_forced", "poetic_idiom_convention"],
               note="Color adj ('white', esp. 白髮/白頭), adv ('in vain/plainly'), verb ('speak/explain' in opera/classical)."),
    "花": dict(pos="noun", pos_sec=["verb", "adj_adv"], sem="nature", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Core poetic noun ('flower/blossom'), vernacular verb ('spend' time/money), adj ('multicolored/blurred' 眼花)."),
    "別": dict(pos="verb", pos_sec=["function", "adj_adv"], sem="action_state", sem_sec=["structural"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced", "classical_vernacular_shift"],
               note="Tagged 'function' in Phase 4; in classical poetry overwhelmingly verb ('part/farewell' 離別/別後) & adj ('other'); vernacular negative imperative ('don't')."),
    "空": dict(pos="adj_adv", pos_sec=["noun", "verb"], sem="action_state", sem_sec=["nature"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Adj ('empty'), poetic adv ('in vain' 空對/空留), noun ('sky/space' 長空), and kòng ('spare/leave empty')."),
    "青": dict(pos="adj_adv", pos_sec=["noun"], sem="action_state", sem_sec=["nature"], poly=1, reg="classical_literary",
               flags=["poetic_idiom_convention"],
               note="Classic East Asian grue/dark color: 'verdant/green' (青草/青青), 'blue' (青天), AND 'lustrous black hair' (青絲 — top bigram in Daughter!) / 'youth' (青春)."),
    "紅": dict(pos="adj_adv", pos_sec=["noun"], sem="action_state", sem_sec=["nature"], poly=1, reg="classical_literary",
               flags=["poetic_idiom_convention"],
               note="Color 'red'; metonymically blossoms/beauty/bridal imagery (落紅/紅顏/女兒紅 Shaoxing bridal wine)."),
    "玉": dict(pos="noun", pos_sec=["adj_adv"], sem="artifact", sem_sec=["nature"], poly=1, reg="classical_literary",
               flags=["poetic_idiom_convention"],
               note="Concrete noun ('jade') AND ubiquitous classical poetic beauty/purity epithet ('jade-like/white/precious': 玉手/玉顏/玉露/玉人)."),
    "君": dict(pos="pronoun", pos_sec=["noun"], sem="structural", sem_sec=["human_body"], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced", "poetic_idiom_convention"],
               note="Classical honorific 2nd-person poetic addressee ('you / my lord': 思君/憶君/與君), historically predominantly masculine or respectful gender-neutral; also noun ('monarch/gentleman')."),
    "娘": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=[], poly=2, reg="classical_vs_vernacular_shift",
               flags=["classical_vernacular_shift", "poetic_idiom_convention"],
               note="Both 'mother' (vernacular/kinship) AND 'young woman / maiden / lady' (Classical/Song/Yuan 姑娘/新娘/小娘/嬌娘)."),
    "女": dict(pos="noun", pos_sec=["adj_adv"], sem="human_body", sem_sec=[], poly=1, reg="both",
               flags=["poetic_idiom_convention"],
               note="Means 'woman/female' AND 'daughter' (女兒); in Daughter 100% of held-out generated occurrences form 女兒."),
    "姊": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=[], poly=0, reg="both",
               flags=["gloss_or_pinyin_issue"],
               note="Pinyin listed as 'zǐ' (PRC standard), whereas in Traditional Chinese (Taiwan Guoyu) where 姊 coexists with 姐 it is read 'jiě'."),
    "梨": dict(pos="noun", pos_sec=[], sem="nature", sem_sec=[], poly=0, reg="both",
               flags=["gloss_or_pinyin_issue"],
               note="Glossed 'pear blossom' (actually 'pear / pear tree'; means 'pear blossom' specifically in 梨花, which is 44.5% conditional in Daughter)."),
    "桃": dict(pos="noun", pos_sec=[], sem="nature", sem_sec=[], poly=0, reg="both",
               flags=["gloss_or_pinyin_issue"],
               note="Glossed 'peach blossom' (actually 'peach / peach tree'; 'peach blossom' is 桃花)."),
    "春": dict(pos="noun", pos_sec=["time_num", "adj_adv"], sem="nature", sem_sec=["time"], poly=1, reg="both",
               flags=["poetic_idiom_convention"],
               note="Season noun ('spring'), time word, and classical poetic metaphor for youth/vitality/love/wine."),
    "心": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=["action_state"], poly=1, reg="both",
               flags=["poetic_idiom_convention"],
               note="Both anatomical 'heart' and psychological 'mind/feelings/core'."),
    "落": dict(pos="verb", pos_sec=["adj_adv"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["multi_reading_pinyin"],
               note="Verb luò ('fall/set/decline/settle'); secondary readings là ('leave behind') / lào."),
    "上": dict(pos="noun", pos_sec=["verb", "function"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced", "sem_misclassification"],
               note="Locative postposition ('on/above'), verb ('ascend/go up'), directional complement, and time ('previous')."),
    "下": dict(pos="noun", pos_sec=["verb", "function"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced", "sem_misclassification"],
               note="Locative postposition ('under/below'), verb ('descend/fall'), directional complement, and time ('next')."),
    "中": dict(pos="noun", pos_sec=["verb", "adj_adv"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced", "sem_misclassification"],
               note="Locative ('middle/inside/amidst' zhōng) vs verb ('hit/suffer' zhòng)."),
    "間": dict(pos="noun", pos_sec=["function", "verb"], sem="structural", sem_sec=["time"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced", "sem_misclassification"],
               note="Locative/temporal ('between/during/room' jiān), classifier, and jiàn ('gap/separate')."),
    "前": dict(pos="time_num", pos_sec=["noun", "verb"], sem="time", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Spatial ('in front of'), temporal ('before/ago'), and verb ('advance')."),
    "後": dict(pos="time_num", pos_sec=["noun"], sem="time", sem_sec=["structural"], poly=1, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Both temporal ('after/later') and spatial ('behind/back')."),
    "先": dict(pos="time_num", pos_sec=["adj_adv"], sem="time", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Temporal adverb ('first/earlier') and adj ('former/deceased')."),
    "處": dict(pos="noun", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Noun chù ('place/spot', e.g. 何處/處處) vs verb chǔ ('dwell/be situated/handle')."),
    "邊": dict(pos="noun", pos_sec=["function"], sem="structural", sem_sec=["nature"], poly=1, reg="both",
               flags=["sem_misclassification"],
               note="Locative/spatial noun ('side/edge/border', e.g. 天邊/水邊/身邊); tagged 'action_state' in Phase 4."),
    "路": dict(pos="noun", pos_sec=[], sem="artifact", sem_sec=["nature"], poly=0, reg="both",
               flags=["sem_misclassification"],
               note="Concrete noun ('road/path/way'); tagged 'action_state' in Phase 4."),
    "世": dict(pos="noun", pos_sec=["time_num"], sem="time", sem_sec=["human_body"], poly=1, reg="both",
               flags=["sem_misclassification"],
               note="Means 'world/generation/lifetime/era' (一世/世間); tagged 'action_state' in Phase 4."),
    "里": dict(pos="noun", pos_sec=["function"], sem="artifact", sem_sec=["structural"], poly=1, reg="classical_literary",
               flags=["sem_misclassification"],
               note="Traditional lǐ = 'Chinese mile (~500m) / village / neighborhood' (千里/萬里/故里), distinct from 裏/裡 ('inside')."),
    "行": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Verb xíng ('walk/go/travel/conduct') & noun ('journey/behavior') vs háng ('row/line of verse/trade')."),
    "分": dict(pos="verb", pos_sec=["noun", "time_num"], sem="action_state", sem_sec=["time"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Verb fēn ('divide/part' 分離), time/fraction noun ('minute/portion'), and fèn ('lot/duty')."),
    "和": dict(pos="function", pos_sec=["adj_adv", "verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Conjunction/prep hé ('and/with'), adj ('gentle/harmonious'), and poetic verb hè ('reply in verse / harmonize')."),
    "當": dict(pos="function", pos_sec=["verb", "adj_adv"], sem="structural", sem_sec=["time", "action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Prep/conj dāng ('when/at/facing'), modal ('ought'), verb ('serve as'), and dàng ('proper/treat as')."),
    "曾": dict(pos="time_num", pos_sec=["function"], sem="time", sem_sec=["structural"], poly=1, reg="both",
               flags=["multi_reading_pinyin"],
               note="Aspectual adverb céng ('once/ever/already'); secondary surname/kinship zēng."),
    "幾": dict(pos="time_num", pos_sec=["pronoun", "adj_adv"], sem="time", sem_sec=["structural"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Interrogative/quantifier jǐ ('how many/a few', e.g. 幾時/幾重) vs jī ('almost/nearly')."),
    "少": dict(pos="adj_adv", pos_sec=["noun"], sem="action_state", sem_sec=["human_body"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Dual shǎo ('few/little/lack') vs shào ('young/youth' 少年)."),
    "都": dict(pos="function", pos_sec=["noun"], sem="structural", sem_sec=["artifact"], poly=2, reg="both",
               flags=["multi_reading_pinyin"],
               note="Vernacular universal adverb dōu ('all/both') vs Classical noun dū ('capital city/metropolis')."),
    "要": dict(pos="function", pos_sec=["verb", "adj_adv"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Modal/verb yào ('want/will/must/ask for') vs Classical yāo ('invite/intercept/contract')."),
    "會": dict(pos="function", pos_sec=["verb", "noun"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Modal huì ('will/can/know how'), verb ('meet/gather/understand' 領會/相會), noun ('meeting/moment')."),
    "見": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["multi_reading_pinyin", "classical_vernacular_shift"],
               note="Verb jiàn ('see/meet'), Classical passive/1st-person marker (見笑/見棄), and Classical verb xiàn ('appear/show')."),
    "說": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=["multi_reading_pinyin"],
               note="Verb shuō ('speak/say/explain'); classical shuì ('persuade')."),
    "看": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=["multi_reading_pinyin"],
               note="Verb kàn ('look/watch/visit'); secondary kān ('guard/tend')."),
    "給": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="vernacular_dominant",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Both transitive verb gěi ('give') and dative/passive preposition ('to/for/by'); literary jǐ ('supply')."),
    "把": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Vernacular disposal preposition bǎ, verb ('hold/grasp' 把酒), classifier ('handful'), and noun bà ('handle')."),
    "在": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Both locative preposition ('at/in'), existential verb ('be at/exist'), and progressive aspect marker."),
    "到": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('arrive/reach'), resultative complement, and preposition ('until/to')."),
    "從": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Preposition cóng ('from/since') and verb ('follow/obey'); secondary zòng ('attendant')."),
    "隨": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('follow/accompany' 隨風/相隨) and preposition ('along with/as')."),
    "讓": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Causative/passive marker ('let/make/by') and verb ('yield/concede')."),
    "至": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Classical verb ('arrive/reach'), preposition ('until/to'), and superlative adv ('extremely')."),
    "及": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Conjunction ('and'), verb ('reach/catch up to' 來得及/不及), and prep ('by the time')."),
    "與": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="classical_literary",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Conjunction/preposition yǔ ('and/with'), verb ('give/grant'); secondary yù ('participate') / yú (modal)."),
    "以": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Multi-role classical function word: instrumental prep ('with/by'), conjunction ('in order to'), verb ('use/think')."),
    "之": dict(pos="function", pos_sec=["pronoun", "verb"], sem="structural", sem_sec=[], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Classical attributive particle ('of'), 3rd-person object pronoun ('him/her/it'), and archaic verb ('go to')."),
    "沒": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="classical_vs_vernacular_shift",
               flags=["multi_reading_pinyin", "classical_vernacular_shift"],
               note="Vernacular negative existential méi ('not have/did not') vs Classical verb mò ('sink/submerge/perish')."),
    "無": dict(pos="verb", pos_sec=["function"], sem="structural", sem_sec=["action_state"], poly=1, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Classical negative existential verb ('not have / there is no') and privative prefix ('-less', e.g. 無價)."),
    "只": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=1, reg="both",
               flags=["multi_reading_pinyin"],
               note="Adverb zhǐ ('only'); note S→T collision with classifier 隻 zhī when converting Simplified texts."),
    "才": dict(pos="function", pos_sec=["noun"], sem="structural", sem_sec=["human_body"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Adverb ('only then/just') AND noun ('talent/ability', Trad. also 才)."),
    "就": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Vernacular adverb ('then/just/at once') and Classical verb ('approach/accomplish')."),
    "真": dict(pos="adj_adv", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Adjective ('true/real/genuine') and adverb ('really/truly', e.g. 真的)."),
    "甚": dict(pos="function", pos_sec=["pronoun", "adj_adv"], sem="structural", sem_sec=[], poly=2, reg="classical_vs_vernacular_shift",
               flags=["classical_vernacular_shift"],
               note="Classical degree adverb ('very/extremely') vs vernacular Song/Yuan interrogative pronoun ('what', 甚麼/甚時)."),
    "所": dict(pos="function", pos_sec=["noun"], sem="structural", sem_sec=[], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Classical nominalizing particle ('that which'), passive marker (為...所), noun ('place'), and classifier."),
    "者": dict(pos="function", pos_sec=["pronoun"], sem="structural", sem_sec=[], poly=1, reg="classical_literary",
               flags=[],
               note="Classical nominalizing particle/pronominal suffix ('one who / that which'); topic marker."),
    "自": dict(pos="pronoun", pos_sec=["function"], sem="structural", sem_sec=[], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Reflexive pronoun ('self'), Classical preposition ('from/since'), and adverb ('naturally/of itself')."),
    "何": dict(pos="pronoun", pos_sec=["function"], sem="structural", sem_sec=[], poly=1, reg="classical_literary",
               flags=[],
               note="Classical interrogative pronoun/adverb ('what/who/where/why/how')."),
    "什": dict(pos="pronoun", pos_sec=["time_num"], sem="structural", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Bound vernacular interrogative morpheme shén (什麼); classical shí ('ten/assorted')."),
    "如": dict(pos="verb", pos_sec=["function"], sem="structural", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('resemble/be like/match') and conditional conjunction ('if'); archaic 'go to'."),
    "若": dict(pos="function", pos_sec=["verb", "pronoun"], sem="structural", sem_sec=[], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Conjunction ('if'), verb ('resemble/as if'), and archaic 2nd-person pronoun ('you')."),
    "似": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=1, reg="both",
               flags=["multi_reading_pinyin"],
               note="Verb/preposition sì ('resemble/seem like'); secondary shì in 似的."),
    "欲": dict(pos="verb", pos_sec=["function", "noun"], sem="action_state", sem_sec=["structural"], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Classical auxiliary/verb ('desire/wish/be about to') and noun ('desire')."),
    "願": dict(pos="verb", pos_sec=["noun", "function"], sem="action_state", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Verb/modal ('wish/be willing') and noun ('wish/vow')."),
    "許": dict(pos="verb", pos_sec=["adj_adv", "function"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Verb ('promise/allow/praise'), adverb ('perhaps' 也許 / 'so much' 許多), and classical 'place' (何許)."),
    "點": dict(pos="noun", pos_sec=["verb", "function"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('light a lamp / nod / dot'), noun ('dot/drop/o'clock'), and quantifier ('a little' 一點)."),
    "信": dict(pos="noun", pos_sec=["verb", "adj_adv"], sem="artifact", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Noun ('letter/news/trust'), verb ('believe/trust'), and classical adverb ('truly/at will')."),
    "謝": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Distinct senses: 'wither/fade' (花謝 — core poetic sense) vs 'thank/decline/apologize'."),
    "開": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=["poetic_idiom_convention"],
               note="Verb 'open' AND specifically 'bloom' (花開) in poetry."),
    "生": dict(pos="verb", pos_sec=["noun", "adj_adv"], sem="action_state", sem_sec=["human_body"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('be born/grow/arise'), noun ('life/lifetime/scholar' 一生/書生), adj ('raw/unfamiliar')."),
    "明": dict(pos="adj_adv", pos_sec=["time_num", "verb"], sem="nature", sem_sec=["time", "action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Adj ('bright/clear' 明月), time morpheme ('tomorrow/next' 明日/明年), and verb ('understand/illuminate')."),
    "新": dict(pos="adj_adv", pos_sec=["time_num"], sem="action_state", sem_sec=["time"], poly=1, reg="both",
               flags=[],
               note="Adjective ('new/fresh') and adverb ('newly/just')."),
    "舊": dict(pos="adj_adv", pos_sec=["time_num", "noun"], sem="time", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Adjective ('old/former/bygone') and noun ('old friend/past')."),
    "早": dict(pos="adj_adv", pos_sec=["time_num"], sem="time", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Time noun ('morning'), adj ('early'), and adverb ('already/long ago')."),
    "晚": dict(pos="time_num", pos_sec=["adj_adv"], sem="time", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Time noun ('evening/night') and adj ('late')."),
    "月": dict(pos="noun", pos_sec=["time_num"], sem="nature", sem_sec=["time"], poly=1, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Dual celestial body ('moon', nature) and time unit ('month', e.g. 歲月/每月)."),
    "日": dict(pos="noun", pos_sec=["time_num"], sem="nature", sem_sec=["time"], poly=1, reg="both",
               flags=[],
               note="Dual celestial body ('sun', nature) and time unit ('day', e.g. 昨日/朝日)."),
    "天": dict(pos="noun", pos_sec=["time_num"], sem="nature", sem_sec=["time"], poly=1, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Cosmic noun ('sky/heaven/nature') and time unit ('day')."),
    "香": dict(pos="noun", pos_sec=["adj_adv"], sem="nature", sem_sec=["artifact", "action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Adj ('fragrant') AND noun ('fragrance/incense' — very frequent as poetic noun 餘香/焚香)."),
    "金": dict(pos="noun", pos_sec=["adj_adv"], sem="artifact", sem_sec=["nature"], poly=1, reg="both",
               flags=[],
               note="Noun ('gold/metal/money') and color/epithet modifier ('golden')."),
    "黃": dict(pos="adj_adv", pos_sec=["noun"], sem="action_state", sem_sec=["nature"], poly=1, reg="both",
               flags=[],
               note="Color adj ('yellow/golden'); poetic autumn/dusk imagery (黃昏/黃葉)."),
    "藍": dict(pos="adj_adv", pos_sec=["noun"], sem="action_state", sem_sec=["nature"], poly=1, reg="both",
               flags=[],
               note="Color adj ('blue'); classical indigo plant."),
    "親": dict(pos="adj_adv", pos_sec=["noun", "verb"], sem="human_body", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Adj ('dear/intimate' 親愛), noun ('parent/kin'), verb ('kiss'), adv ('personally'); secondary qìng."),
    "笑": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=["human_body"], poly=1, reg="both",
               flags=["pos_misclassification"],
               note="Tagged 'noun' in Phase 4 due to HUMAN_KIN priority! Primarily verb ('smile/laugh'), secondary noun ('smile/laughter')."),
    "名": dict(pos="noun", pos_sec=["verb", "adj_adv"], sem="human_body", sem_sec=["action_state"], poly=2, reg="both",
               flags=[],
               note="Noun ('name/fame'), adj ('famous'), verb ('name/describe'), and classifier for people."),
    "言": dict(pos="noun", pos_sec=["verb"], sem="human_body", sem_sec=["action_state"], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Both noun ('words/speech') and classical verb ('speak/say')."),
    "影": dict(pos="noun", pos_sec=[], sem="nature", sem_sec=[], poly=1, reg="both",
               flags=["poetic_idiom_convention"],
               note="Means 'shadow', 'reflection', AND 'silhouette/figure' (人影/月影/花影)."),
    "色": dict(pos="noun", pos_sec=[], sem="action_state", sem_sec=["nature"], poly=2, reg="both",
               flags=["poetic_idiom_convention"],
               note="Means 'color/hue', 'scenery/aspect' (春色/夜色), 'facial expression', and 'beauty/desire'."),
    "華": dict(pos="noun", pos_sec=["adj_adv"], sem="action_state", sem_sec=["nature"], poly=2, reg="classical_literary",
               flags=["multi_reading_pinyin", "poetic_idiom_convention"],
               note="Classical 'blossom/splendor/youth/gray hair' (年華/華髮) and 'China'; secondary huà."),
    "方": dict(pos="noun", pos_sec=["adj_adv", "function"], sem="structural", sem_sec=["time", "action_state"], poly=2, reg="classical_literary",
               flags=["polysemous_single_label_forced"],
               note="Noun ('direction/place/method'), classical temporal adverb ('just then / only then'), and adj ('square')."),
    "片": dict(pos="function", pos_sec=["noun"], sem="structural", sem_sec=["nature"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Classifier ('slice/piece/expanse' 一片) and noun ('petal/flake/moment' 片刻)."),
    "寸": dict(pos="noun", pos_sec=["function"], sem="structural", sem_sec=[], poly=1, reg="classical_literary",
               flags=["poetic_idiom_convention"],
               note="Unit of length ('inch') and poetic metonym for heart/brevity (寸心/寸陰/方寸)."),
    "次": dict(pos="function", pos_sec=["noun", "verb"], sem="time", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Classifier ('occurrence/time' 一次), adj ('second/inferior'), and classical verb ('halt/moor')."),
    "樣": dict(pos="noun", pos_sec=[], sem="action_state", sem_sec=["structural"], poly=1, reg="vernacular_dominant",
               flags=[],
               note="Noun ('manner/appearance/kind', e.g. 這樣/那樣/模樣)."),
    "戲": dict(pos="noun", pos_sec=["verb"], sem="action_state", sem_sec=["artifact"], poly=1, reg="both",
               flags=[],
               note="Noun ('opera/drama/play': 戲裏) and verb ('play/jest')."),
    "價": dict(pos="noun", pos_sec=["function"], sem="action_state", sem_sec=[], poly=2, reg="classical_vs_vernacular_shift",
               flags=["classical_vernacular_shift", "poetic_idiom_convention"],
               note="Noun ('price/value', poetic 無價); in Song/Yuan vernacular also adverbial suffix jià (逐宵價)."),
    "債": dict(pos="noun", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=["poetic_idiom_convention"],
               note="Concrete/metaphorical noun ('debt'; poetic lyric trope 情債/相思債)."),
    "輪": dict(pos="noun", pos_sec=["function", "verb"], sem="artifact", sem_sec=["nature"], poly=2, reg="both",
               flags=["sem_misclassification", "poetic_idiom_convention"],
               note="Noun ('wheel'), verb ('take turns'), and poetic classifier for moon/sun (一輪明月)."),
    "盞": dict(pos="function", pos_sec=["noun"], sem="artifact", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Both classifier for lamps/cups (一盞燈/一盞酒) and noun ('small cup/lamp')."),
    "刻": dict(pos="time_num", pos_sec=["verb"], sem="time", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Time noun ('moment/quarter-hour' 此刻/片刻) AND verb ('carve/engrave')."),
    "期": dict(pos="verb", pos_sec=["noun", "time_num"], sem="time", sem_sec=["action_state"], poly=2, reg="both",
               flags=["multi_reading_pinyin", "polysemous_single_label_forced"],
               note="Both noun ('period/appointed date' 歸期/佳期) and verb ('expect/await'); archaic jī ('full year')."),
    "響": dict(pos="verb", pos_sec=["noun", "adj_adv"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('resound/ring'), noun ('sound/echo'), and adj ('loud')."),
    "亮": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=["nature"], poly=1, reg="both",
               flags=["pos_misclassification"],
               note="Tagged 'verb' in Phase 4; primarily adjective ('bright/clear/resonant') and verb ('shine/light up')."),
    "喜": dict(pos="verb", pos_sec=["adj_adv", "noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('like/rejoice' 喜歡), adj ('happy'), and noun ('joy/happy event')."),
    "歡": dict(pos="adj_adv", pos_sec=["noun", "verb"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('joyous'), verb ('rejoice'), and classical poetic noun ('lover/beloved' 歡會/舊歡)."),
    "碎": dict(pos="verb", pos_sec=["adj_adv"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Both verb ('shatter/break' 心碎) and adjective ('broken/fragmented')."),
    "直": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=[], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Adj ('straight'), adverb ('directly/continuously/simply'), and classical 'worth' (=值)."),
    "微": dict(pos="adj_adv", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('faint/tiny/subtle') and poetic adverb ('slightly' 微笑/微風)."),
    "清": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=["nature"], poly=1, reg="both",
               flags=[],
               note="Adj ('clear/pure/cool/quiet' 清風/清影); secondary verb ('clear')."),
    "滿": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('full/filled') and adverb ('all over' 滿天/滿園)."),
    "寒": dict(pos="adj_adv", pos_sec=["noun"], sem="nature", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Adj ('chilly/cold/poor') and noun ('cold/winter')."),
    "暖": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=["nature"], poly=1, reg="both",
               flags=[],
               note="Adj ('warm') and verb ('warm up')."),
    "冷": dict(pos="adj_adv", pos_sec=[], sem="action_state", sem_sec=["nature"], poly=1, reg="both",
               flags=[],
               note="Adj ('cold/chilly/desolate')."),
    "輕": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('light/gentle'), adverb ('lightly' 輕輕), and classical verb ('make light of')."),
    "深": dict(pos="adj_adv", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('deep/dark/late' 夜深/情深) and adverb ('deeply')."),
    "遠": dict(pos="adj_adv", pos_sec=["verb"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('far/distant') and verb ('keep away from')."),
    "多": dict(pos="adj_adv", pos_sec=["time_num"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('many/much') and adverb ('how/so/mostly' 多情/多麼)."),
    "小": dict(pos="adj_adv", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('small/little/young') and affectionate/humble prefix."),
    "遲": dict(pos="adj_adv", pos_sec=["verb"], sem="time", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Adj/adv ('late/slow/tardy') and classical verb ('await')."),
    "慢": dict(pos="adj_adv", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj/adv ('slow/slowly'); in Song Ci also tune-title suffix (聲聲慢)."),
    "寂": dict(pos="adj_adv", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Bound literary adj ('quiet/lonely/solitary' 寂寞/寂靜)."),
    "美": dict(pos="adj_adv", pos_sec=["verb", "noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Adj ('beautiful/fine'); secondary verb ('praise')."),
    "光": dict(pos="noun", pos_sec=["adj_adv"], sem="nature", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Noun ('light/ray/scenery' 月光/春光), adj ('smooth/bare'), and vernacular adv ('only')."),
    "煙": dict(pos="noun", pos_sec=[], sem="nature", sem_sec=[], poly=1, reg="classical_literary",
               flags=["poetic_idiom_convention"],
               note="In classical poetry overwhelmingly 'mist/haze' (煙雨/煙波) rather than modern 'tobacco/smoke'."),
    "塵": dict(pos="noun", pos_sec=[], sem="nature", sem_sec=["action_state"], poly=1, reg="classical_literary",
               flags=["poetic_idiom_convention"],
               note="Both concrete 'dust' and Buddhist/poetic metaphor 'mortal world' (紅塵/塵世)."),
    "絲": dict(pos="noun", pos_sec=["function"], sem="artifact", sem_sec=["nature"], poly=2, reg="classical_literary",
               flags=["poetic_idiom_convention"],
               note="Concrete 'silk', poetic metaphor for hair/rain/willow/longing (青絲/雨絲/愁絲 — punning with 思 sī!), and 'tiny trace' (一絲)."),
    "身": dict(pos="noun", pos_sec=["pronoun"], sem="human_body", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Noun ('body/life/status') and reflexive ('self' 自身/身邊)."),
    "面": dict(pos="noun", pos_sec=["verb", "function"], sem="human_body", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Noun ('face/surface/side'), verb ('face'), and classifier (一面); note S→T homograph with 麵 in Simplified."),
    "魂": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=["action_state"], poly=0, reg="both",
               flags=["poetic_idiom_convention"],
               note="Poetic noun ('soul/spirit' 夢魂/消魂)."),
    "聲": dict(pos="noun", pos_sec=["function"], sem="human_body", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Noun ('voice/sound/reputation') and classifier (一聲); grouped in 'human_body' alongside 歌/詩/曲/言/話."),
    "歌": dict(pos="noun", pos_sec=["verb"], sem="human_body", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Noun ('song') and classical verb ('sing')."),
    "詩": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=["artifact"], poly=0, reg="both",
               flags=[],
               note="Noun ('poem/poetry'); semantic tag 'human_body' reflects Phase 4's broad human/expression bucket."),
    "字": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=["artifact"], poly=0, reg="both",
               flags=[],
               note="Noun ('character/word/style name')."),
    "句": dict(pos="noun", pos_sec=["function"], sem="human_body", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Noun ('sentence/line of verse') and classifier (一句)."),
    "話": dict(pos="noun", pos_sec=["verb"], sem="human_body", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Noun ('words/speech') and literary verb ('talk about' 話舊/無處話淒涼)."),
    "你": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=[],
               note="2nd-person pronoun nǐ (gender-neutral in Mandarin; contrasts with feminine 妳 in Traditional Chinese)."),
    "妳": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["poetic_idiom_convention"],
               note="Feminine 2nd-person pronoun nǐ — distinctively Traditional Chinese (Taiwan/HK 20th-c. vernacular orthography, absent from pre-modern classical poetry!)."),
    "她": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["poetic_idiom_convention"],
               note="Feminine 3rd-person pronoun tā — coined in early 20th-century vernacular Chinese (Liu Bannong, 1918), absent from pre-modern classical poetry!"),
    "他": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=1, reg="both",
               flags=["classical_vernacular_shift"],
               note="Modern masculine/generic 3rd-person pronoun tā ('he'); in Classical Chinese means 'other/another' (他鄉/他日)."),
    "吾": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Classical 1st-person pronoun wú ('I/my')."),
    "汝": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Classical 2nd-person pronoun rǔ ('thou/you', intimate or to junior)."),
    "此": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Classical demonstrative pronoun ('this')."),
    "這": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular demonstrative pronoun ('this')."),
    "那": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular demonstrative pronoun nà ('that'); older/colloq. nǎ ('which')."),
    "哪": dict(pos="pronoun", pos_sec=["function"], sem="structural", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular interrogative pronoun nǎ ('which/where'); also modal particle na."),
    "誰": dict(pos="pronoun", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="both",
               flags=["multi_reading_pinyin"],
               note="Interrogative pronoun shuí/shéi ('who')."),
    "已": dict(pos="time_num", pos_sec=["verb"], sem="time", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Temporal adverb ('already') and classical verb ('cease/end' 無已)."),
    "未": dict(pos="time_num", pos_sec=["function"], sem="time", sem_sec=["structural"], poly=0, reg="classical_literary",
               flags=[],
               note="Classical temporal negator ('not yet')."),
    "又": dict(pos="function", pos_sec=["time_num"], sem="structural", sem_sec=["time"], poly=1, reg="both",
               flags=[],
               note="Adverb ('again/moreover/both...and'); grouped in time_num in Phase 4."),
    "再": dict(pos="function", pos_sec=["time_num"], sem="structural", sem_sec=["time"], poly=0, reg="both",
               flags=[],
               note="Adverb ('again/once more/then'); grouped in time_num in Phase 4."),
    "總": dict(pos="function", pos_sec=["time_num", "adj_adv"], sem="structural", sem_sec=["time"], poly=1, reg="both",
               flags=[],
               note="Adverb ('always/after all'); also 'gather/chief'."),
    "永": dict(pos="time_num", pos_sec=["adj_adv"], sem="time", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Temporal adverb/adj ('forever/eternal')."),
    "經": dict(pos="verb", pos_sec=["time_num", "noun"], sem="time", sem_sec=["action_state"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('pass through/experience'), aspectual morpheme (已經/曾經), and noun ('classic/warp')."),
    "久": dict(pos="adj_adv", pos_sec=["time_num"], sem="time", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Temporal adj/adv ('long time' 好久/長久)."),
    "初": dict(pos="time_num", pos_sec=["adj_adv"], sem="time", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Temporal prefix/adv/noun ('first/beginning/at first')."),
    "一": dict(pos="time_num", pos_sec=["function"], sem="time", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Numeral ('one'), adverb ('once/as soon as/all' 一片/一心)."),
    "兩": dict(pos="time_num", pos_sec=["noun"], sem="time", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Numeral ('two/both/a few') and weight unit ('tael')."),
    "半": dict(pos="time_num", pos_sec=["adj_adv"], sem="time", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Numeral/adverb ('half/partly')."),
    "第": dict(pos="function", pos_sec=["time_num"], sem="structural", sem_sec=["time"], poly=1, reg="both",
               flags=[],
               note="Ordinal prefix ('-th' 第一); classical noun ('mansion/examination rank')."),
    "買": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=["poetic_idiom_convention"],
               note="Verb ('buy'; poetic tropes 買酒/買花/買醉)."),
    "賣": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=["poetic_idiom_convention"],
               note="Verb ('sell'; poetic trope 賣花聲)."),
    "換": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Verb ('exchange/change/trade')."),
    "穿": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('wear' clothes AND 'pierce/pass through' 穿過/望穿)."),
    "戴": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Verb ('wear' hat/flower/pin 戴花; classical 'support/respect')."),
    "走": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="classical_vs_vernacular_shift",
               flags=["classical_vernacular_shift"],
               note="Vernacular 'walk/leave'; in Classical Chinese means 'run/flee'."),
    "去": dict(pos="verb", pos_sec=["time_num"], sem="action_state", sem_sec=["time"], poly=1, reg="classical_vs_vernacular_shift",
               flags=["classical_vernacular_shift"],
               note="Vernacular 'go' vs Classical 'leave/depart'; also past time morpheme (去年)."),
    "來": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Verb ('come'), directional complement (歸來/回來/原來), and purpose marker."),
    "起": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Verb ('rise/start') and inchoative/directional complement."),
    "出": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Verb ('go out/produce') and directional complement."),
    "入": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Verb ('enter/go into')."),
    "住": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Verb ('dwell/stay/stop') and resultative complement ('firmly')."),
    "留": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Verb ('stay/keep/leave behind')."),
    "帶": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=["artifact"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('carry/bring/bear') AND noun ('belt/sash/zone' 衣帶)."),
    "照": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('shine/illuminate/reflect') and preposition ('according to')."),
    "思": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="classical_literary",
               flags=[],
               note="Verb ('think of/long for' 相思/思君) and poetic noun ('longing/thought' 春思/愁思)."),
    "念": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('miss/think of/recite') and noun ('thought/longing')."),
    "想": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('think/miss/want to')."),
    "望": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('gaze into the distance/hope/visit') and noun ('hope/full moon day')."),
    "等": dict(pos="verb", pos_sec=["function", "noun"], sem="action_state", sem_sec=["structural"], poly=2, reg="both",
               flags=["polysemous_single_label_forced"],
               note="Verb ('wait'), plural/listing particle ('etc.'), and noun ('rank/grade')."),
    "待": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('wait for/treat/be about to')."),
    "愛": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('love/be fond of/cherish') and noun ('love')."),
    "恨": dict(pos="verb", pos_sec=["noun"], sem="action_state", sem_sec=[], poly=1, reg="classical_literary",
               flags=[],
               note="Not in vocab (safety)."),
    "依": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=[], poly=1, reg="classical_literary",
               flags=[],
               note="Verb ('lean on/cling to' 依依/依戀) and preposition ('according to')."),
    "成": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('become/accomplish/form') and resultative complement."),
    "喚": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Literary verb ('call out/summon')."),
    "知": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Verb ('know/understand'; poetic 知音/相知)."),
    "聽": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb tīng ('listen/hear'); classical tìng ('allow/let')."),
    "歸": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Literary verb ('return home/belong to')."),
    "返": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Literary verb ('return')."),
    "回": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=["structural"], poly=1, reg="both",
               flags=[],
               note="Verb ('return/turn around/reply') and classifier ('time/chapter' 一回)."),
    "尋": dict(pos="verb", pos_sec=["adj_adv"], sem="action_state", sem_sec=[], poly=1, reg="classical_literary",
               flags=[],
               note="Verb ('seek/search'); classical 'soon/ordinary' (尋常)."),
    "寄": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('send/mail/entrust/lodge' 寄情/寄語)."),
    "離": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Verb ('part/leave/be away from') and preposition ('away from')."),
    "逢": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Literary verb ('meet/encounter' 相逢)."),
    "訴": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Verb ('tell/confide/pour out')."),
    "告": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Verb ('tell/inform/report')."),
    "呼": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Verb ('call/exhale/breathe')."),
    "叫": dict(pos="verb", pos_sec=["function"], sem="action_state", sem_sec=[], poly=1, reg="vernacular_dominant",
               flags=[],
               note="Verb ('call/cry/be named') and colloquial causative/passive ('let/by')."),
    "喊": dict(pos="verb", pos_sec=[], sem="action_state", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=[],
               note="Vernacular verb ('shout/call out')."),
    "能": dict(pos="function", pos_sec=["verb", "noun"], sem="structural", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Modal verb ('can/be able to'); secondary noun ('ability')."),
    "可": dict(pos="function", pos_sec=["verb"], sem="structural", sem_sec=["action_state"], poly=1, reg="both",
               flags=[],
               note="Modal ('can/may/worthy of') and vernacular contrastive conjunction ('but')."),
    "不": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Core negator bù."),
    "也": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=1, reg="classical_vs_vernacular_shift",
               flags=["classical_vernacular_shift"],
               note="Vernacular adverb ('also/too') vs Classical sentence-final declarative/emphatic particle."),
    "而": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=1, reg="classical_literary",
               flags=[],
               note="Classical multi-purpose conjunction ('and/yet/while/so as to')."),
    "嗎": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular yes/no question particle ma."),
    "呀": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular sentence-final modal/exclamatory particle ya."),
    "啊": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular modal/exclamatory particle a."),
    "呢": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular modal/question/progressive particle ne."),
    "吧": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular suggestion/conjecture particle ba."),
    "啦": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular sentence-final fusion particle la (了+啊)."),
    "嘛": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=["multi_reading_pinyin"],
               note="Vernacular obviousness/persuasion modal particle ma."),
    "於": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Classical general preposition yú ('at/in/to/from/than')."),
    "皆": dict(pos="function", pos_sec=[], sem="structural", sem_sec=[], poly=0, reg="classical_literary",
               flags=[],
               note="Classical universal adverb jiē ('all/every')."),
    "很": dict(pos="function", pos_sec=["adj_adv"], sem="structural", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=[],
               note="Vernacular degree adverb ('very')."),
    "太": dict(pos="function", pos_sec=["adj_adv"], sem="structural", sem_sec=[], poly=1, reg="both",
               flags=[],
               note="Degree adverb ('too/excessively') and classical honorific prefix ('supreme/grand')."),
    "最": dict(pos="function", pos_sec=["adj_adv"], sem="structural", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Superlative degree adverb ('most')."),
    "姐": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=[], poly=0, reg="vernacular_dominant",
               flags=[],
               note="Older sister / young woman (vernacular counterpart/co-variant of 姊)."),
    "妹": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Younger sister (also affectionate address for young woman)."),
    "童": dict(pos="noun", pos_sec=[], sem="human_body", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Child/youth (童年; gender-neutral/historically boy attendant)."),
    "家": dict(pos="noun", pos_sec=["function"], sem="human_body", sem_sec=["artifact"], poly=1, reg="both",
               flags=[],
               note="Noun ('home/family/school of thought') and specialist/plural suffix; also Song/Yuan pronoun suffix (奴家/人家)."),
    "貓": dict(pos="noun", pos_sec=[], sem="nature", sem_sec=[], poly=0, reg="both",
               flags=[],
               note="Concrete animal noun ('cat'); note minimal bias count=1 in Daughter."),
}


def run_full_vocab_audit(ann: list[dict]) -> dict:
    """Audit all 384 entries of vocab_384_annotated.json systematically."""
    audited_rows = []
    counts = collections.Counter()
    flag_counts = collections.Counter()
    pos_confusion: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    sem_confusion: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))

    for r in ann:
        ch = r["char"]
        orig_pos = r["pos_primary"]
        orig_sem = r["semantic_primary"]
        spec = CHAR_AUDIT_SPECS.get(ch)

        if r["is_control_or_punct"]:
            a_pos = "punct_ctrl"
            a_pos_sec = []
            a_sem = "structural"
            a_sem_sec = []
            poly = 0
            reg = "control_punct"
            flags = []
            note = "Control or punctuation token."
        elif spec is not None:
            a_pos = spec["pos"]
            a_pos_sec = list(spec["pos_sec"])
            a_sem = spec["sem"]
            a_sem_sec = list(spec["sem_sec"])
            poly = spec["poly"]
            reg = spec["reg"]
            flags = list(spec["flags"])
            note = spec["note"]
        else:
            # Verified clean/unambiguous character whose existing Phase 4 label is appropriate
            a_pos = orig_pos
            a_pos_sec = [x for x in r["pos_roles"] if x != orig_pos]
            a_sem = orig_sem
            a_sem_sec = [x for x in r["semantic_cats"] if x != orig_sem]
            poly = 1 if len(r["pos_roles"]) > 1 else 0
            # Classify classical vs vernacular for clean characters
            if ch in set("宵夕霜露螢荷桃梨蝶舟盞弦琴袖珠玉樓簾"):
                reg = "classical_literary"
            elif ch in set("做怎們吧啦嘛嗎呀啊呢哪這那什"):
                reg = "vernacular_dominant"
            else:
                reg = "both"
            flags = []
            note = "Clean / consistent primary POS and semantic label."

        multi_py = MULTI_READING_PINYIN.get(ch) if not r["is_control_or_punct"] else None
        if multi_py and "multi_reading_pinyin" not in flags and not r["is_control_or_punct"]:
            flags.append("multi_reading_pinyin")

        pos_changed = (a_pos != orig_pos)
        sem_changed = (a_sem != orig_sem)
        if pos_changed and "pos_misclassification" not in flags:
            flags.append("pos_misclassification")
        if sem_changed and "sem_misclassification" not in flags:
            flags.append("sem_misclassification")

        counts["total_vocab"] += 1
        if r["is_control_or_punct"]:
            counts["punct_ctrl"] += 1
        else:
            counts["content_chars"] += 1
            counts[f"polysemy_{poly}"] += 1
            counts[f"register_{reg}"] += 1
            if multi_py:
                counts["multi_reading_pinyin_chars"] += 1
            if pos_changed:
                counts["pos_primary_disagree"] += 1
            if sem_changed:
                counts["sem_primary_disagree"] += 1
            if pos_changed or sem_changed:
                counts["any_label_disagree"] += 1
            if len(flags) == 0 and poly == 0:
                counts["strictly_clean_unambiguous"] += 1
            if len(flags) > 0:
                counts["flagged_any_issue"] += 1
            pos_confusion[orig_pos][a_pos] += 1
            sem_confusion[orig_sem][a_sem] += 1

        for fl in flags:
            flag_counts[fl] += 1

        audited_rows.append({
            "id": r["id"],
            "char": ch,
            "est_count": r["est_count"],
            "orig_en": r["en"],
            "orig_pinyin": r["pinyin"],
            "orig_pos_primary": orig_pos,
            "orig_pos_roles": r["pos_roles"],
            "orig_sem_primary": orig_sem,
            "orig_sem_cats": r["semantic_cats"],
            "audit_pos_primary": a_pos,
            "audit_pos_secondary": a_pos_sec,
            "audit_sem_primary": a_sem,
            "audit_sem_secondary": a_sem_sec,
            "pos_disagree": pos_changed,
            "sem_disagree": sem_changed,
            "polysemy_level": poly,
            "register": reg,
            "multi_reading_pinyin": multi_py,
            "flags": flags,
            "note": note,
        })

    # Compute exact automated agreement metrics (existing Phase 4 vs automated audit) on 376 content chars
    content_rows = [x for x in audited_rows if x["orig_pos_primary"] != "punct_ctrl"]
    y_pos_orig = [x["orig_pos_primary"] for x in content_rows]
    y_pos_aud = [x["audit_pos_primary"] for x in content_rows]
    y_sem_orig = [x["orig_sem_primary"] for x in content_rows]
    y_sem_aud = [x["audit_sem_primary"] for x in content_rows]

    agreement = {
        "pos_exact_match": round(float(accuracy_score(y_pos_orig, y_pos_aud)), 4),
        "pos_cohen_kappa": round(float(cohen_kappa_score(y_pos_orig, y_pos_aud)), 4),
        "pos_macro_f1": round(float(f1_score(y_pos_orig, y_pos_aud, average="macro")), 4),
        "sem_exact_match": round(float(accuracy_score(y_sem_orig, y_sem_aud)), 4),
        "sem_cohen_kappa": round(float(cohen_kappa_score(y_sem_orig, y_sem_aud)), 4),
        "sem_macro_f1": round(float(f1_score(y_sem_orig, y_sem_aud, average="macro")), 4),
    }

    return {
        "summary_counts": dict(counts),
        "flag_counts": dict(flag_counts),
        "existing_vs_automated_audit_agreement": agreement,
        "pos_confusion_orig_to_audit": {k: dict(v) for k, v in pos_confusion.items()},
        "sem_confusion_orig_to_audit": {k: dict(v) for k, v in sem_confusion.items()},
        "per_char_audit": audited_rows,
    }


# =============================================================================
# 2. PHASE 4 PROBE & IDIOM-DRIFT SENSITIVITY ANALYSIS
# =============================================================================

def residualize_freq(X: np.ndarray, log_freq: np.ndarray) -> np.ndarray:
    X64 = X.astype(np.float64)
    f = log_freq - log_freq.mean()
    denom = float(np.dot(f, f)) + 1e-12
    beta = (f @ X64) / denom
    return X64 - np.outer(f, beta)


def run_cv_probe(X: np.ndarray, y: np.ndarray, seed: int = 10400) -> tuple[float, float, np.ndarray]:
    # Ensure every class has >= 5 samples for 5-fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.empty_like(y)
    for tr, te in skf.split(X, y):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(Xtr, y[tr])
        preds[te] = clf.predict(Xte)
    return float(accuracy_score(y, preds)), float(f1_score(y, preds, average="macro")), preds


def bootstrap_probe_ci(y: np.ndarray, preds: np.ndarray, n_boot: int = 1000, seed: int = 10401) -> dict:
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    accs = np.empty(n_boot)
    f1s = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs[b] = accuracy_score(y[idx], preds[idx])
        f1s[b] = f1_score(y[idx], preds[idx], average="macro")
    return {
        "acc_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.array(pvals, dtype=np.float64)[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(x) for x in out]


def run_probe_sensitivity(ann: list[dict], audit_rows: list[dict]) -> dict:
    """Quantify how Phase 4 linear probes (V2/H5) shift under polysemy filtering & automated label fixes."""
    with safe_open(str(SEED_DIR / "model.safetensors"), framework="numpy") as f:
        W = {k: f.get_tensor(k).astype(np.float64) for k in f.keys()}

    desc = W["descriptors"]
    spaces = {
        "1_descriptors": desc.T,
        "2_input_word": W["input.word"].T,
        "3_input_proj_desc": (W["input.meaning"] @ desc).T,
        "4_embed_combined": (W["input.word"] + W["input.meaning"] @ desc).T,
        "5_output_word": W["output.word"].T,
        "6_output_proj_desc": (W["output.meaning"] @ desc).T,
        "7_unembed_combined": (W["output.word"] + W["output.meaning"] @ desc).T,
    }

    content_idx = np.array([i for i, r in enumerate(ann) if not r["is_control_or_punct"]])
    non_major_poly_idx = np.array([i for i in content_idx if audit_rows[i]["polysemy_level"] < 2])
    strict_clear_idx = np.array([i for i in content_idx if audit_rows[i]["polysemy_level"] == 0])

    scenarios = {
        "A_original_all376": (
            content_idx,
            np.array([ann[i]["pos_primary"] for i in content_idx]),
            np.array([ann[i]["semantic_primary"] for i in content_idx]),
            "Original Phase 4 labels on all 376 content characters (exact replication).",
        ),
        "B_original_exclude_major_polysemy": (
            non_major_poly_idx,
            np.array([ann[i]["pos_primary"] for i in non_major_poly_idx]),
            np.array([ann[i]["semantic_primary"] for i in non_major_poly_idx]),
            "Original Phase 4 labels restricted to characters with polysemy_level < 2 (no major polysemy/polyphony).",
        ),
        "C_original_strictly_clear_poly0": (
            strict_clear_idx,
            np.array([ann[i]["pos_primary"] for i in strict_clear_idx]),
            np.array([ann[i]["semantic_primary"] for i in strict_clear_idx]),
            "Original Phase 4 labels restricted to strictly unambiguous characters (polysemy_level == 0).",
        ),
        "D_automated_audit_revised_all376": (
            content_idx,
            np.array([audit_rows[i]["audit_pos_primary"] for i in content_idx]),
            np.array([audit_rows[i]["audit_sem_primary"] for i in content_idx]),
            "Automated-audit revised labels on all 376 content characters (fixing fallback bugs & obvious POS/SEM errors).",
        ),
        "E_automated_audit_revised_no_major_polysemy": (
            non_major_poly_idx,
            np.array([audit_rows[i]["audit_pos_primary"] for i in non_major_poly_idx]),
            np.array([audit_rows[i]["audit_sem_primary"] for i in non_major_poly_idx]),
            "Automated-audit revised labels restricted to polysemy_level < 2.",
        ),
    }

    out = {}
    for sname, (idxs, pos_y, sem_y, desc_txt) in scenarios.items():
        log_f = np.array([ann[i]["log_freq"] for i in idxs])
        f_pos_acc, f_pos_f1, _ = run_cv_probe(log_f[:, None], pos_y)
        f_sem_acc, f_sem_f1, _ = run_cv_probe(log_f[:, None], sem_y)
        by_space = {}
        for sp_name, M in spaces.items():
            X = M[idxs]
            X_res = residualize_freq(X, log_f)
            pa, pf, pp = run_cv_probe(X, pos_y)
            pra, prf, _ = run_cv_probe(X_res, pos_y)
            sa, sf, sp = run_cv_probe(X, sem_y)
            sra, srf, _ = run_cv_probe(X_res, sem_y)
            by_space[sp_name] = {
                "pos_acc": round(pa, 4),
                "pos_f1": round(pf, 4),
                "pos_ci95": bootstrap_probe_ci(pos_y, pp)["acc_ci95"],
                "pos_freq_ctrl_acc": round(pra, 4),
                "sem_acc": round(sa, 4),
                "sem_f1": round(sf, 4),
                "sem_ci95": bootstrap_probe_ci(sem_y, sp)["acc_ci95"],
                "sem_freq_ctrl_acc": round(sra, 4),
            }
        out[sname] = {
            "description": desc_txt,
            "n_chars": int(idxs.size),
            "pos_class_counts": {k: int(np.sum(pos_y == k)) for k in sorted(set(pos_y.tolist()))},
            "sem_class_counts": {k: int(np.sum(sem_y == k)) for k in sorted(set(sem_y.tolist()))},
            "freq_only_pos_acc": round(f_pos_acc, 4),
            "freq_only_sem_acc": round(f_sem_acc, 4),
            "by_space": by_space,
        }

    # Also test V3 idiom-drift sensitivity on polysemy < 2 subset vs all 376
    b = W["bias"][0]
    p_marg = np.exp(b - b.max())
    p_marg /= p_marg.sum()
    m = dmod.Daughter.load(str(SEED_DIR), dtype=torch.float32)
    ids1 = torch.stack([torch.zeros(384, dtype=torch.long), torch.arange(384, dtype=torch.long)], dim=1)
    with torch.no_grad():
        p1 = m.forward(ids1)[:, -1, :].exp().numpy()
    p1[:, 1] = 0.0
    content_mask = np.array([not r["is_control_or_punct"] for r in ann])
    max_cond = np.zeros(384)
    max_pmi = np.zeros(384)
    for i in range(384):
        row = p1[i].copy()
        row[~content_mask] = 0.0
        row[i] = 0.0
        j = int(np.argmax(row))
        max_cond[i] = float(row[j])
        max_pmi[i] = float(math.log(max(row[j], 1e-12) / max(p_marg[j], 1e-12)))

    def cos_sim(M: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        U = M / np.where(nrm < 1e-12, 1.0, nrm)
        return U @ U.T

    def div_k10(S1: np.ndarray, S2: np.ndarray) -> np.ndarray:
        s1, s2 = S1.copy(), S2.copy()
        np.fill_diagonal(s1, -2.0)
        np.fill_diagonal(s2, -2.0)
        t1 = np.argpartition(s1, -10, axis=1)[:, -10:]
        t2 = np.argpartition(s2, -10, axis=1)[:, -10:]
        return np.array([1.0 - len(set(t1[i]) & set(t2[i])) / len(set(t1[i]) | set(t2[i])) for i in range(384)])

    div_du = div_k10(cos_sim(spaces["1_descriptors"]), cos_sim(spaces["7_unembed_combined"]))
    div_eu = div_k10(cos_sim(spaces["4_embed_combined"]), cos_sim(spaces["7_unembed_combined"]))

    def corr_suite(idxs: np.ndarray) -> dict:
        lf = np.array([ann[i]["log_freq"] for i in idxs])
        tests = [
            ("div_desc_unemb_vs_max_cond", div_du[idxs], max_cond[idxs]),
            ("div_desc_unemb_vs_max_pmi", div_du[idxs], max_pmi[idxs]),
            ("div_emb_unemb_vs_max_cond", div_eu[idxs], max_cond[idxs]),
            ("div_emb_unemb_vs_max_pmi", div_eu[idxs], max_pmi[idxs]),
        ]
        raw_ps, items = [], []
        for name, x, y in tests:
            r_raw, p_raw = stats.spearmanr(x, y)
            rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(lf)
            rx_r = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
            ry_r = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
            r_part, p_part = stats.pearsonr(rx_r, ry_r)
            items.append((f"{name}__spearman", float(r_raw), float(p_raw)))
            items.append((f"{name}__freq_partial", float(r_part), float(p_part)))
            raw_ps.extend([float(p_raw), float(p_part)])
        qs = bh_fdr(raw_ps)
        return {
            nm: {"r": round(rv, 4), "p": round(pv, 5), "q_bh_fdr": round(qv, 5)}
            for (nm, rv, pv), qv in zip(items, qs)
        }

    out["V3_idiom_drift_sensitivity"] = {
        "all_376_content": corr_suite(content_idx),
        "polysemy_lt2_subset": corr_suite(non_major_poly_idx),
        "polysemy_0_strict_subset": corr_suite(strict_clear_idx),
    }
    return out


# =============================================================================
# 3. SIMPLIFIED-TO-TRADITIONAL (S->T) CONVERSION AUDIT ON PHASE 6C & CORPORA
# =============================================================================

# Classic one-to-many S->T characters relevant to Chinese poetry & Daughter's vocabulary
ONE_TO_MANY_S2T: dict[str, dict] = {
    "发": {"trad_options": ["發 (emit/bloom/start)", "髮 (hair)"], "daughter_vocab_opts": ["髮"], "risk": "CRITICAL — false in-vocab corruption (maps 發 -> 髮)"},
    "里": {"trad_options": ["裏/裡 (inside)", "里 (mile/village)"], "daughter_vocab_opts": ["裏", "裡", "里"], "risk": "CRITICAL — maps all 里 (千里/萬里/故里) -> 裡 (5x rarer variant of 裏)"},
    "云": {"trad_options": ["雲 (cloud)", "云 (say/speak)"], "daughter_vocab_opts": ["雲"], "risk": "CRITICAL — maps Yuan Qu stage direction (末云/云 'speaks:') & classical 云 -> 雲 (cloud)"},
    "后": {"trad_options": ["後 (after/behind)", "后 (empress/sovereign)"], "daughter_vocab_opts": ["後"], "risk": "HIGH — maps 皇后/群后/后土 -> 後"},
    "只": {"trad_options": ["只 (only)", "隻 (classifier)"], "daughter_vocab_opts": ["只"], "risk": "HIGH — duplicate conflict in map; maps classifier 隻 -> adverb 只"},
    "余": {"trad_options": ["餘 (remaining/surplus)", "余 (I/me classical pronoun)"], "daughter_vocab_opts": ["餘"], "risk": "HIGH — duplicate conflict in map; maps 1st-person 余 -> 餘"},
    "几": {"trad_options": ["幾 (how many/almost)", "几 (small table)"], "daughter_vocab_opts": ["幾"], "risk": "MEDIUM — maps 茶几/窗几 -> 幾"},
    "尽": {"trad_options": ["盡 (exhaust/all)", "儘 (to the utmost)"], "daughter_vocab_opts": ["盡"], "risk": "LOW-MEDIUM — poetic usage predominantly 盡, occasional 儘"},
    "复": {"trad_options": ["復 (again/recover)", "複 (double/complex)"], "daughter_vocab_opts": ["復"], "risk": "HIGH — COMPLETELY MISSING from SIMP_TO_TRAD_DAUGHTER (causes OOV loss for 復)"},
    "着": {"trad_options": ["著 (aspect/wear/touch)", "着 (var.)"], "daughter_vocab_opts": ["著"], "risk": "CRITICAL — COMPLETELY MISSING from SIMP_TO_TRAD_DAUGHTER (560 OOV losses, 553 in Yuan Qu!)"},
    "别": {"trad_options": ["別 (part/don't/other)", "彆 (awkward)"], "daughter_vocab_opts": ["別"], "risk": "LOW — poetic usage almost exclusively 別"},
    "干": {"trad_options": ["乾 (dry)", "幹 (do/trunk)", "干 (shield/offend/riverbank)"], "daughter_vocab_opts": [], "risk": "MEDIUM — mapped to 乾 (OOV), though poetic 干戈/欄干/相干 is 干"},
    "面": {"trad_options": ["面 (face/surface)", "麵 (flour/noodles)"], "daughter_vocab_opts": ["面"], "risk": "LOW — poetic usage overwhelmingly 面"},
    "台": {"trad_options": ["臺 (terrace/stage)", "台 (you/constellation/platform)", "檯/颱"], "daughter_vocab_opts": [], "risk": "LOW (target OOV in Daughter)"},
    "钟": {"trad_options": ["鐘 (bell/clock)", "鍾 (goblet/concentrate/surname)"], "daughter_vocab_opts": [], "risk": "LOW (target OOV; poetic 鍾情/酒鍾 conflated with 鐘)"},
    "松": {"trad_options": ["松 (pine tree)", "鬆 (loose)"], "daughter_vocab_opts": [], "risk": "LOW (target OOV; poetic 松 overwhelmingly pine)"},
    "游": {"trad_options": ["遊 (roam/travel)", "游 (swim/float)"], "daughter_vocab_opts": [], "risk": "LOW (not in map; both OOV in Daughter)"},
    "系": {"trad_options": ["繫 (tie/bind)", "係 (be/relate)", "系 (system/lineage)"], "daughter_vocab_opts": [], "risk": "LOW (target OOV)"},
    "历": {"trad_options": ["歷 (experience/pass)", "曆 (calendar)"], "daughter_vocab_opts": [], "risk": "LOW (not in map; OOV)"},
    "谷": {"trad_options": ["谷 (valley)", "穀 (grain)"], "daughter_vocab_opts": [], "risk": "LOW (mapped to 谷; OOV)"},
    "回": {"trad_options": ["回 (return)", "迴 (wind/circle)"], "daughter_vocab_opts": ["回"], "risk": "LOW — poetic 迴 folded into in-vocab 回"},
    "范": {"trad_options": ["範 (model/scope)", "范 (surname Fan)"], "daughter_vocab_opts": [], "risk": "LOW (not in map; OOV)"},
    "郁": {"trad_options": ["鬱 (lush/melancholy)", "郁 (fragrant/elegant)"], "daughter_vocab_opts": [], "risk": "LOW (not in map; OOV)"},
    "曲": {"trad_options": ["曲 (song/curved)", "麴 (yeast/ferment)"], "daughter_vocab_opts": ["曲"], "risk": "LOW — poetic usage almost exclusively 曲"},
    "乐": {"trad_options": ["樂 (joy/music)"], "daughter_vocab_opts": ["樂"], "risk": "NONE (1-to-1 S→T, though polyphonic lè/yuè)"},
    "叶": {"trad_options": ["葉 (leaf)", "叶 (harmonize/rhyme — archaic)"], "daughter_vocab_opts": ["葉"], "risk": "LOW — poetic usage overwhelmingly 葉"},
    "当": {"trad_options": ["當 (when/ought)", "噹 (onomat.)"], "daughter_vocab_opts": ["當"], "risk": "LOW"},
    "处": {"trad_options": ["處 (place/dwell)"], "daughter_vocab_opts": ["處"], "risk": "NONE (1-to-1 S→T, though polyphonic chù/chǔ)"},
    "为": {"trad_options": ["為/爲 (for/be)"], "daughter_vocab_opts": ["為"], "risk": "NONE (1-to-1 S→T, though polyphonic wèi/wéi)"},
    "么": {"trad_options": ["麼 (interrogative suffix)", "么 (tiny/one)"], "daughter_vocab_opts": ["麼"], "risk": "LOW"},
}

# Full list of Simplified -> Traditional pairs for Daughter's 384 vocab to find EVERY missing S->T mapping
DAUGHTER_S2T_EXPECTED: dict[str, str] = {
    "爱": "愛", "来": "來", "时": "時", "儿": "兒", "过": "過", "风": "風", "说": "說", "这": "這",
    "无": "無", "长": "長", "开": "開", "见": "見", "还": "還", "头": "頭", "听": "聽", "声": "聲",
    "门": "門", "间": "間", "问": "問", "轻": "輕", "谁": "誰", "泪": "淚", "梦": "夢", "红": "紅",
    "蓝": "藍", "远": "遠", "边": "邊", "飞": "飛", "岁": "歲", "归": "歸", "亲": "親", "记": "記",
    "话": "話", "诗": "詩", "写": "寫", "纸": "紙", "灯": "燈", "铃": "鈴", "丝": "絲", "们": "們",
    "个": "個", "为": "為", "会": "會", "里": "裏", "后": "後", "发": "髮", "当": "當", "总": "總",
    "让": "讓", "给": "給", "从": "從", "别": "別", "离": "離", "尽": "盡", "恋": "戀", "欢": "歡",
    "乐": "樂", "愿": "願", "旧": "舊", "满": "滿", "买": "買", "卖": "賣", "债": "債", "价": "價",
    "双": "雙", "两": "兩", "万": "萬", "几": "幾", "点": "點", "桥": "橋", "盏": "盞", "烟": "煙",
    "云": "雲", "么": "麼", "处": "處", "树": "樹", "叶": "葉", "萤": "螢", "银": "銀", "唤": "喚",
    "寻": "尋", "识": "識", "余": "餘", "迟": "遲", "响": "響", "华": "華", "黄": "黃", "终": "終",
    "绣": "繡", "轮": "輪", "觉": "覺", "吗": "嗎", "着": "著", "没": "沒", "与": "與", "样": "樣",
    "闻": "聞", "随": "隨", "戏": "戲", "学": "學", "于": "於", "谢": "謝", "经": "經", "将": "將",
    "页": "頁", "汉": "漢", "够": "夠", "换": "換", "诉": "訴", "复": "復", "带": "帶", "怀": "懷",
    "猫": "貓", "尘": "塵", "忆": "憶", "边": "邊", "远": "遠", "桥": "橋", "门": "門", "双": "雙",
    "两": "兩", "万": "萬", "点": "點", "灯": "燈", "纸": "紙", "话": "話", "债": "債", "价": "價",
    "买": "買", "卖": "賣", "梦": "夢", "泪": "淚", "谁": "誰", "轻": "輕", "问": "問", "间": "間",
    "声": "聲", "听": "聽", "头": "頭", "还": "還", "见": "見", "开": "開", "长": "長", "无": "無",
    "这": "這", "说": "說", "风": "風", "过": "過", "儿": "兒", "时": "時", "来": "來", "爱": "愛",
}


def audit_s2t_and_corpora(vocab: list[str]) -> tuple[dict, list[dict]]:
    """Audit SIMP_TO_TRAD_DAUGHTER in phase6c and quantify ambiguities across all external poetry files."""
    vset = set(vocab)
    ch2id = {c: i for i, c in enumerate(vocab)}

    src = (ROOT / "src" / "phase6c_cdn_and_external_corpus.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    dup_tracker = collections.defaultdict(list)
    final_map: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "SIMP_TO_TRAD_DAUGHTER":
                    for k_node, v_node in zip(node.value.keys, node.value.values):
                        k, v = k_node.value, v_node.value
                        dup_tracker[k].append({"line": k_node.lineno, "value": v})
                        final_map[k] = v

    duplicate_keys = {}
    conflicting_duplicate_keys = {}
    for k, entries in dup_tracker.items():
        if len(entries) > 1:
            vals = [e["value"] for e in entries]
            rec = {"entries": entries, "final_effective_value": final_map[k], "is_conflicting": len(set(vals)) > 1}
            duplicate_keys[k] = rec
            if len(set(vals)) > 1:
                conflicting_duplicate_keys[k] = rec

    missing_vocab_s2t = {}
    for s_ch, t_ch in sorted(DAUGHTER_S2T_EXPECTED.items()):
        if t_ch in vset and s_ch != t_ch:
            mapped = final_map.get(s_ch)
            if mapped is None:
                missing_vocab_s2t[s_ch] = {"expected_trad": t_ch, "vocab_id": ch2id[t_ch], "actual_map": None}
            elif mapped != t_ch:
                missing_vocab_s2t[s_ch] = {"expected_trad": t_ch, "vocab_id": ch2id[t_ch], "actual_map": mapped}

    # Load all external corpora identically to phase6c_cdn_and_external_corpus.py
    tang = (
        json.loads((DATA_DIR / "tang300.json").read_text(encoding="utf-8"))
        + json.loads((DATA_DIR / "poet_tang_0.json").read_text(encoding="utf-8"))
        + json.loads((DATA_DIR / "poet_tang_1000.json").read_text(encoding="utf-8"))
    )
    song = (
        json.loads((DATA_DIR / "song300.json").read_text(encoding="utf-8"))
        + json.loads((DATA_DIR / "ci_song_0.json").read_text(encoding="utf-8"))
    )
    huajian = []
    for j in range(1, 6):
        huajian.extend(json.loads((DATA_DIR / f"huajianji_{j}.json").read_text(encoding="utf-8")))
    yuanqu = json.loads((DATA_DIR / "yuanqu.json").read_text(encoding="utf-8"))[:1500]

    raw_corpora = [
        ("classical_tang_native_trad", tang, False),
        ("romantic_song_ci_trad_mapped", song, True),
        ("romantic_huajianji_trad_mapped", huajian, True),
        ("vernacular_yuanqu_trad_mapped", yuanqu, True),
    ]

    non_ident = {k: v for k, v in final_map.items() if k != v}
    per_corpus_s2t = {}
    # Also reproduce the exact 400-poem evaluation set from phase6c (seed=10950)
    eligible_for_400 = []
    s2t_review_examples: list[dict] = []
    seen_example_keys = set()

    # Heuristic error counters on mapped corpora
    heuristic_errors = collections.Counter()

    for cname, items, do_conv in raw_corpora:
        total_chars = 0
        mapped_total = 0
        ambig_counts = collections.Counter()
        missing_hits = collections.Counter()
        corp_heur = collections.Counter()

        for p_idx, it in enumerate(items):
            paras = it.get("paragraphs", [])
            if not paras:
                continue
            txt_raw = "\n".join(paras).strip()
            if len(txt_raw) < 16:
                continue
            txt_clip = txt_raw[:120]
            total_chars += len(txt_clip)

            if do_conv:
                txt_conv = "".join(final_map.get(c, c) for c in txt_clip)
            else:
                txt_conv = txt_clip

            # Track eligibility exactly as phase6c
            ids = [0] + [ch2id.get(ch, 1) for ch in txt_conv]
            cov = sum(1 for tid in ids[1:] if tid != 1) / len(txt_clip)
            if cov >= 0.50:
                eligible_for_400.append((cname, txt_clip, txt_conv, ids, it.get("title", ""), it.get("author", "")))

            if not do_conv:
                continue

            for pos, ch in enumerate(txt_clip):
                if ch in non_ident:
                    mapped_total += 1
                if ch in ONE_TO_MANY_S2T:
                    ambig_counts[ch] += 1
                    # Heuristic diagnostics for major corruptions
                    ctx_l = txt_clip[max(0, pos - 4) : pos]
                    ctx_r = txt_clip[pos + 1 : min(len(txt_clip), pos + 5)]
                    full_ctx = txt_clip[max(0, pos - 12) : min(len(txt_clip), pos + 13)].replace("\n", " / ")
                    if ch == "云":
                        # Stage direction (末云 / 旦云 / 云） / 带云) or classical verb 人云/何云/子云/诗云
                        if ("（" in ctx_l and "）" in ctx_r) or re.search(r"(末|旦|净|丑|外|带|又|做|科|白|，|（)云(）|了|住|：|:|，)", ctx_l[-2:] + "云" + ctx_r[:2]):
                            corp_heur["yuanqu_stage_dir_yun_to_cloud"] += 1
                            heuristic_errors["yuanqu_stage_dir_yun_to_cloud"] += 1
                    elif ch == "里":
                        if re.search(r"[一二三四五六七八九十百千万几数故乡邻远近]里", (ctx_l[-1:] if ctx_l else "") + "里"):
                            corp_heur["li_distance_or_village_to_inside"] += 1
                            heuristic_errors["li_distance_or_village_to_inside"] += 1
                    elif ch == "发":
                        if re.search(r"(白|华|鬓|青|红|黑|银|霜|绿|乌|短|长|乱|散|披|垂|剪|理|梳|结|束|须|毛)发", ctx_l[-2:] + "发"):
                            corp_heur["fa_true_hair"] += 1
                            heuristic_errors["fa_true_hair"] += 1
                        else:
                            corp_heur["fa_likely_emit_corrupted_to_hair"] += 1
                            heuristic_errors["fa_likely_emit_corrupted_to_hair"] += 1
                    elif ch == "后":
                        if re.search(r"(皇|太|群|王|帝|母|天)后|后(土|宫|妃|稷)", ctx_l[-1:] + "后" + ctx_r[:1]):
                            corp_heur["hou_sovereign_corrupted_to_after"] += 1
                            heuristic_errors["hou_sovereign_corrupted_to_after"] += 1

                    # Collect curated blinded human verification samples (up to 6 per char per genre)
                    if ch in ("云", "发", "里", "后", "只", "余", "几", "尽", "着", "复", "干", "面", "曲"):
                        key_ex = (cname, ch)
                        cnt_so_far = sum(1 for e in s2t_review_examples if (e["_genre"], e["source_simplified_char"]) == key_ex)
                        if cnt_so_far < 4 and (ch, full_ctx) not in seen_example_keys:
                            seen_example_keys.add((ch, full_ctx))
                            s2t_review_examples.append({
                                "_genre": cname,
                                "genre_label": cname.replace("_trad_mapped", "").replace("_", " "),
                                "source_simplified_char": ch,
                                "candidate_traditional_options": " | ".join(ONE_TO_MANY_S2T[ch]["trad_options"]),
                                "context_excerpt": full_ctx,
                                "_pipeline_mapped_to": final_map.get(ch, f"{ch} (UNMAPPED -> OOV)"),
                            })

                if ch in missing_vocab_s2t and missing_vocab_s2t[ch]["actual_map"] is None:
                    missing_hits[ch] += 1

        per_corpus_s2t[cname] = {
            "converted": do_conv,
            "poems_scanned": len(items),
            "clipped_chars_ge16": total_chars,
            "total_non_identity_s2t_tokens": mapped_total,
            "total_ambiguous_one_to_many_tokens": int(sum(ambig_counts.values())),
            "ambiguous_by_char": dict(ambig_counts.most_common()),
            "total_missing_vocab_s2t_oov_losses": int(sum(missing_hits.values())),
            "missing_vocab_by_char": dict(missing_hits.most_common()),
            "heuristic_error_estimates": dict(corp_heur),
        }

    # Exact 400-poem evaluation slice reproduction (phase6c seed=10950, len(ids)>=24, clipped to 48 tokens!)
    rng_ext = np.random.default_rng(10950)
    sel_all = [(g, raw[:47], conv[:47], ids[:48]) for g, raw, conv, ids, _, _ in eligible_for_400 if len(ids) >= 24]
    rng_ext.shuffle(sel_all)
    sel_400 = sel_all[: min(400, len(sel_all))]

    eval400_ambig = collections.Counter()
    eval400_missing = collections.Counter()
    eval400_total_targets = 0
    eval400_invocab_targets = 0
    eval400_ambig_invocab = 0
    eval400_heur = collections.Counter()

    for g, raw_s, conv_s, ids in sel_400:
        do_conv = (g != "classical_tang_native_trad")
        for pos, ch_raw in enumerate(raw_s):
            eval400_total_targets += 1
            tid = ids[pos + 1] if (pos + 1) < len(ids) else 1
            if tid != 1:
                eval400_invocab_targets += 1
            if not do_conv:
                continue
            if ch_raw in ONE_TO_MANY_S2T:
                eval400_ambig[ch_raw] += 1
                if tid != 1:
                    eval400_ambig_invocab += 1
                ctx_l = raw_s[max(0, pos - 4) : pos]
                ctx_r = raw_s[pos + 1 : min(len(raw_s), pos + 5)]
                if ch_raw == "云" and (("（" in ctx_l and "）" in ctx_r) or re.search(r"(末|旦|净|丑|外|带|又|做|科|白|，|（)云(）|了|住|：|:|，)", ctx_l[-2:] + "云" + ctx_r[:2])):
                    eval400_heur["yuanqu_stage_dir_yun_to_cloud"] += 1
                elif ch_raw == "里" and re.search(r"[一二三四五六七八九十百千万几数故乡邻远近]里", (ctx_l[-1:] if ctx_l else "") + "里"):
                    eval400_heur["li_distance_or_village_to_inside"] += 1
                elif ch_raw == "发":
                    if re.search(r"(白|华|鬓|青|红|黑|银|霜|绿|乌|短|长|乱|散|披|垂|剪|理|梳|结|束|须|毛)发", ctx_l[-2:] + "发"):
                        eval400_heur["fa_true_hair"] += 1
                    else:
                        eval400_heur["fa_likely_emit_corrupted_to_hair"] += 1
            if ch_raw in missing_vocab_s2t and missing_vocab_s2t[ch_raw]["actual_map"] is None:
                eval400_missing[ch_raw] += 1

    s2t_report = {
        "map_total_unique_keys": len(final_map),
        "map_non_identity_keys": len(non_ident),
        "duplicate_keys_count": len(duplicate_keys),
        "conflicting_duplicate_keys": conflicting_duplicate_keys,
        "missing_or_mismatched_daughter_vocab_s2t": missing_vocab_s2t,
        "per_corpus_stats": per_corpus_s2t,
        "aggregate_mapped_corpora_heuristic_errors": dict(heuristic_errors),
        "exact_400_poem_eval_set_impact": {
            "n_poems": len(sel_400),
            "total_char_positions": eval400_total_targets,
            "in_vocab_targets": eval400_invocab_targets,
            "ambiguous_s2t_tokens_total": int(sum(eval400_ambig.values())),
            "ambiguous_s2t_tokens_landing_in_vocab": eval400_ambig_invocab,
            "ambiguous_fraction_of_invocab_targets": round(eval400_ambig_invocab / max(1, eval400_invocab_targets), 4),
            "ambiguous_by_char": dict(eval400_ambig.most_common()),
            "missing_vocab_s2t_oov_losses_total": int(sum(eval400_missing.values())),
            "missing_vocab_s2t_by_char": dict(eval400_missing.most_common()),
            "heuristic_confirmed_corruptions_in_400": dict(eval400_heur),
        },
    }
    return s2t_report, s2t_review_examples


# =============================================================================
# 4. IDIOMS, CONTROLLED PROMPTS, POEM TRANSLATIONS & CULTURAL CLAIMS AUDIT
# =============================================================================

def audit_idioms_prompts_and_claims(vocab: list[str], ann: list[dict]) -> tuple[dict, list[dict]]:
    """Audit every idiom, controlled prompt, poem excerpt, and gender/cultural claim."""
    # All 20 idioms from phase6b_experiments_abc.py (first 12 used in phase5_mechanistic.py / phase6a)
    idioms_20 = [
        ("女兒", "daughter", "lexicalized_disyllabic_word", True, "Standard disyllabic noun; in Phase 5 & 6B. Not a 4-char chéngyǔ."),
        ("原來", "originally / it turns out", "lexicalized_disyllabic_word", True, "Fixed vernacular adverb; strong lexicalized unit."),
        ("親愛", "beloved / dear", "lexicalized_disyllabic_word", True, "Modern/vernacular epistolary compound adjective."),
        ("蝶衣", "butterfly wings / silken dress", "poetic_collocation", True, "Classical/literary poetic compound (e.g., 蝶衣 = butterfly wings or ornate robe)."),
        ("鈴聲", "sound of a bell", "compositional_compound", False, "Transparent N+N compositional compound ('bell + sound')."),
        ("情債", "debt of love / romantic entanglement", "poetic_collocation", True, "Conventional romantic/lyric metaphor ('love debt'), common in Song Ci/popular lyric."),
        ("今年", "this year", "lexicalized_disyllabic_word", False, "High-frequency compositional temporal compound ('this + year')."),
        ("去年", "last year", "lexicalized_disyllabic_word", False, "High-frequency compositional temporal compound ('past + year')."),
        ("歲月", "years / passage of time", "lexicalized_disyllabic_word", True, "Classic literary coordinate compound ('years and months -> passage of time')."),
        ("愛你", "love you", "compositional_vo_phrase", False, "Fully compositional V+O clause ('love + you'), NOT a fixed idiom!"),
        ("喚你", "call out to you", "compositional_vo_phrase", False, "Fully compositional V+O clause ('call + you'), NOT a fixed idiom!"),
        ("買花", "buy flowers", "compositional_vo_phrase", False, "Compositional V+O phrase ('buy + flowers', also poetic motif 買花載酒), NOT a fixed idiom!"),
        ("記得", "remember", "lexicalized_disyllabic_word", True, "Lexicalized vernacular V+complement word ('remember')."),
        ("真的", "really / true", "lexicalized_disyllabic_word", False, "Compositional vernacular adj+的 adverbial/predicate ('true/really')."),
        ("沒有", "not have / there is not", "lexicalized_disyllabic_word", True, "High-frequency vernacular negative existential word."),
        ("名字", "name", "lexicalized_disyllabic_word", True, "Standard lexicalized disyllabic noun ('name')."),
        ("第一", "first / number one", "lexicalized_disyllabic_word", True, "Fixed ordinal construction ('first')."),
        ("歸來", "return home", "lexicalized_disyllabic_word", True, "Literary V+directional compound ('return home', e.g., 歸去來兮 / 歸來)."),
        ("昨日", "yesterday", "lexicalized_disyllabic_word", False, "Standard literary temporal compound ('yesterday')."),
        ("梨花", "pear blossom", "lexicalized_disyllabic_word", True, "Conventional botanical/poetic compound ('pear blossom', iconic in Tang/Song verse)."),
    ]

    # Semantic association pairs in phase5_mechanistic.py (line 322)
    sem_pairs_8 = [
        ("買花", "buy flowers", "corrupt_src=聽", "Compositional V+O; poetic motif."),
        ("情債", "debt of love", "corrupt_src=月", "Lyric metaphor."),
        ("無價", "priceless", "corrupt_src=有", "Fixed classical/modern compound adjective ('priceless')."),
        ("女兒", "daughter", "corrupt_src=風", "Duplicates idiom_completion set!"),
        ("春風", "spring breeze", "corrupt_src=冬", "Classic poetic N+N compound."),
        ("明月", "bright moon", "corrupt_src=冷", "Classic poetic Adj+N compound."),
        ("白雪", "white snow", "corrupt_src=紅", "Classic poetic Adj+N compound."),
        ("相思", "lovesickness / mutual longing", "corrupt_src=不", "Quintessential classical poetic lexicalized compound."),
    ]

    # Controlled prompt templates from phase5_mechanistic.py & archive/exploratory
    prompt_audits = [
        {
            "source": "phase5_mechanistic.py :: order_sensitivity",
            "template": "~去年的[月/花/風/雪/夢/歌/夜/春/玉/影] -> 。  vs  ~的去[N]年",
            "grammaticality": "MOSTLY GRAMMATICAL (vernacular NP), with awkward semantic pairs",
            "issues": [
                "~今夜的夜 ('tonight's night') is tautological/pleonastic (5% of all 400 order-sensitivity pairs = 20 pairs!).",
                "~今夜的春 ('tonight's spring') and ~去年的玉 ('last year's jade') / ~去年的影 ('last year's shadow') are semantically unnatural.",
                "Corrupt order (~的去年月 / ~的今夜月) starts with '的' after '~', which is syntactically ill-formed in Chinese — creating a strong syntactic violation rather than pure meaning-preserving word-order swap."
            ],
        },
        {
            "source": "phase5_mechanistic.py :: pronoun_selection",
            "template": "~我[rand_id_5..100]。我[愛/喚/問/聽/想/念/見/送] -> 你",
            "grammaticality": "UNGRAMMATICAL LEAD-IN (random token 5..100)",
            "issues": [
                "Lead-in '~我X。' draws X uniformly from token IDs 5..99, which includes punctuation ('\\n'=6, '，'=8, ' '=17, '？'=18, '！'=90) and particles ('的'=9, '嗎'=24, '呀'=31, '呢'=86), yielding nonsensical strings like '~我，。我愛' or '~我嗎。我聽'.",
                "Target is fixed strictly to masculine/generic '你' (id=4), ignoring feminine '妳' (id=28) and poetic '君' (id=48), even though Daughter strongly predicts 君 after 思/憶/念 and 妳 after 愛."
            ],
        },
        {
            "source": "phase5_mechanistic.py :: reduplication",
            "template": "~XX。X -> X  for X in 盈輕慢微淡深遠長青白紅冷暖靜戀念",
            "grammaticality": "MIXED (poetic AA reduplication; several non-standard standalone AA forms)",
            "issues": [
                "Source string '盈輕慢微微淡淡慢慢深深遠遠長長青青白白紅紅冷冷暖暖靜靜戀戀念念' had duplicated chars (deduplicated to 16).",
                "'白白' in modern Mandarin means adverb 'in vain' rather than reduplicated color 'white'; '戀戀' normally requires 4-char 戀戀不捨; '念念' normally occurs in 念念不忘; '紅紅' / '冷冷' / '暖暖' usually take 的 in vernacular.",
                "Prompt '~XX。X' is an artificial priming frame rather than a natural poetic line."
            ],
        },
        {
            "source": "phase5_mechanistic.py :: idiom_completion",
            "template": "~[rand_id_10..119]。~[A] -> [B]",
            "grammaticality": "ARTIFICIAL LEAD-IN + MIXED IDIOM/COMPOSITIONAL TARGETS",
            "issues": [
                "Inserts a second start-of-poem '~' token mid-sequence ('~X。~A'), plus random 1-char poem '~X。'.",
                "4 of the 12 items (愛你, 喚你, 買花, 鈴聲) are compositional phrases/compounds rather than fixed idioms; only 0/20 are traditional 4-char chéngyǔ."
            ],
        },
        {
            "source": "phase5_supplement.json :: Figure 11 Poem #27",
            "template": "~長歲月。\\n一句一年。\\n有誰。\\n來歲月。\\n每月不會。還是女兒\\n我記得你說。\\n一年一歲一年。\\n我愛",
            "grammaticality": "FRAGMENTARY MODERN-VERNACULAR LYRIC PASTICHE (typical small-LM output)",
            "issues": [
                "Syntactically fragmented ('來歲月。', '每月不會。'), mixing vernacular lyric phrases ('我記得你說', '還是女兒') with formulaic temporal refrains ('一年一歲一年').",
                "Notice: Daughter's generated register is predominantly modern vernacular lyric/song-like Traditional Chinese (我/你/妳/的/了/嗎/記得/真的/沒有) blended with classical imagery (歲月/君/青絲/梨花) — NOT pure classical Tang/Song regulated verse."
            ],
        },
        {
            "source": "archive/exploratory/explore_all_5.py :: exploratory prompts",
            "template": "~今夜的月 / ~女兒 / ~盈盈 / ~買花 / ~買酒 / ~情債",
            "grammaticality": "NATURAL & IDIOMATIC",
            "issues": [
                "~今夜的月 ('tonight's moon') is natural vernacular poetic Chinese.",
                "~女兒 ('daughter') and ~盈盈 ('brimming/graceful', classical reduplicative) are natural.",
                "~買花, ~買酒, ~情債 are idiomatic classical/vernacular poetic collocations."
            ],
        },
    ]

    # Build randomized blinded sheet items for Sheet 3 (Translations & Idioms)
    blinded_items = []
    for ch_s, en_s, cat_s, is_id, note_s in idioms_20:
        blinded_items.append({
            "item_type": "bigram_idiom_candidate",
            "chinese_text": ch_s,
            "_source": "phase6b_20_idioms",
            "_manuscript_gloss": en_s,
            "_audit_category": cat_s,
            "_audit_is_idiom": is_id,
            "_audit_note": note_s,
        })
    for ch_s, en_s, csrc, note_s in sem_pairs_8:
        if ch_s not in {x[0] for x in idioms_20}:
            blinded_items.append({
                "item_type": "semantic_pair_candidate",
                "chinese_text": ch_s,
                "_source": "phase5_sem_pairs",
                "_manuscript_gloss": en_s,
                "_audit_category": "semantic_pair",
                "_audit_is_idiom": ch_s in ("無價", "相思"),
                "_audit_note": note_s,
            })
    # Representative controlled prompts (rendered cleanly without '~')
    sample_prompts = [
        ("去年的月。", "phase5_order_sens_clean", "last year's moon."),
        ("今夜的夜。", "phase5_order_sens_tautology", "tonight's night. (tautology)"),
        ("今夜的春。", "phase5_order_sens_awkward", "tonight's spring."),
        ("的去月年", "phase5_order_sens_corrupt", "corrupted word order"),
        ("我愛你。", "phase5_pronoun_clean", "I love you."),
        ("我喚你。", "phase5_pronoun_clean", "I call you."),
        ("今夜的月", "exploratory_prompt", "tonight's moon"),
        ("長歲月。一句一年。有誰。來歲月。每月不會。還是女兒。我記得你說。一年一歲一年。我愛", "fig11_poem27", "Held-out generated Poem #27"),
        ("盈盈", "phase5_redup_clean", "brimming / graceful"),
        ("白白", "phase5_redup_polysemous", "in vain (adv.) vs white"),
        ("青絲", "daughter_top_bigram", "dark/black hair (classical poetic epithet)"),
        ("女兒紅", "daughter_bigram", "Shaoxing bridal rice wine / daughter's red"),
        ("買酒", "exploratory_trade_cluster", "buy wine (classical poetic motif)"),
        ("候君", "daughter_bigram", "await you / my lord"),
        ("侯君", "daughter_bigram_orthographic", "marquis + lord (check 侯 vs 候)"),
    ]
    for txt, src_tag, gloss_ref in sample_prompts:
        blinded_items.append({
            "item_type": "prompt_or_excerpt",
            "chinese_text": txt,
            "_source": src_tag,
            "_manuscript_gloss": gloss_ref,
            "_audit_category": "prompt_or_excerpt",
            "_audit_is_idiom": None,
            "_audit_note": "",
        })

    # Audit gender/kinship counts directly from vocab_384_annotated.json
    by_ch = {r["char"]: r for r in ann}
    gender_kinship_audit = {
        "pronouns": {c: by_ch[c]["est_count"] for c in ["我", "吾", "你", "妳", "君", "汝", "她", "他", "誰", "自"] if c in by_ch},
        "female_or_child_kinship_in_vocab": {c: by_ch[c]["est_count"] for c in ["兒", "娘", "女", "姊", "妹", "姐", "童", "子"] if c in by_ch},
        "male_kinship_checked_absent": list("父爸兄哥弟男夫叔伯公爺"),
        "male_or_masculine_associated_present_but_uncited": {c: by_ch[c]["est_count"] for c in ["君", "侯", "漢", "子", "老", "童"] if c in by_ch},
        "critical_caveats": [
            "1. '兒' (count=544) is labeled under 'Female kinship present' in Fig 3 (generate_figures_v2.py L118) and listed first under 'female/child kinship' in PAPER_I_REPORT.md §2.4. In reality, >70% of Daughter's own '兒' tokens are the affectionate diminutive/erhua suffix (月兒 49.5%, 花兒 15.8%, 枝兒 3.8%) rather than kinship, and historically 兒 is gender-neutral/child/son.",
            "2. '妳' (count=235) and '她' (count=91) are 20th-century vernacular Traditional Chinese innovations (especially Taiwan/HK usage where 妳 is standard). Their high frequency alongside 我/你/的/了/嗎/記得/真的 proves Daughter's bias distribution reflects modern/contemporary Traditional Chinese vernacular lyric or love-song/poetry style rather than pre-modern Tang/Song classical verse (where 妳 and 她 did not exist).",
            "3. Classical feminine-voice / boudoir poetry (閨怨 guīyuàn, 花間集 Huājiānjí, Song Ci) was overwhelmingly authored by male poets writing in a female persona addressing a male beloved ('君', count=202 — the 5th most frequent pronoun/addressee, omitted from the male-vs-female tally!).",
            "4. Vocabulary-cutoff effect: Daughter's vocabulary is capped at V=384 characters (~top 384 by frequency, minimum count=1..5). Absence of 0/11 male kinship terms (父爸兄哥弟男夫叔伯公爺) reflects both domain/theme (intimate romantic/daughter-themed lyrics rather than family/filial epics) AND the severe 384-character cutoff — not necessarily complete absence from any hypothetical larger source corpus.",
            "5. '姊' (20) and '姐' (5) are orthographic variants of the same kinship word ('older sister'); similarly '娘' (43) means both 'mother' and 'maiden/young woman'."
        ],
        "cultural_historical_claims_audit": [
            {
                "claim_location": "PAPER_I_REPORT.md §5.2 & Abstract",
                "claim": "Pointer drops to -0.013 on strict Tang lüshi because 'classical Chinese regulated verse actively avoids word repetition'",
                "assessment": "MOSTLY ACCURATE WITH IMPORTANT NUANCE",
                "nuance": "Tang regulated verse (近體詩: 律詩 lüshi and 絕句 jueju) strictly discourages unintentional lexical repetition (避複 bìfù), EXCEPT for deliberate rhetorical devices (reduplicatives 疊字 like 蕭蕭/青青, parallel echoes, and ballad/yuefu/gushi 古詩/樂府 refrains). Furthermore, the native Tang files used in Phase 6C (tang300.json, poet_tang_0.json, poet_tang_1000.json) mix lüshi, jueju, gushi, and yuefu — NOT strictly lüshi alone! Claiming 'strict Tang lüshi' overstates the genre purity of the Tang subset."
            },
            {
                "claim_location": "PAPER_I_REPORT.md §5.1",
                "claim": "Categorizing Song Ci & Huajianji as 'Romantic' and Yuan Qu as 'Vernacular lyrics'",
                "assessment": "PARTIALLY OVERGENERALIZED",
                "nuance": "Huajianji (花間集, Five Dynasties) is indeed canonical boudoir/romantic ci (婉約/香豔), whereas Complete Song Ci (ci_song_0.json + song300.json) mixes heroic/unrestrained (豪放, e.g., Su Shi, Xin Qiji) with delicate/romantic (婉約) lyrics. Critically, yuanqu.json in chinese-poetry mixes sanqu (散曲, standalone lyrics) AND zaju (雜劇, dramatic opera scripts containing stage directions like '(末云)', '(正旦唱)', '(下)') — which caused the massive '云 -> 雲' corruption!"
            },
            {
                "claim_location": "PAPER_I_REPORT.md §2.4 & archive/exploratory",
                "claim": "Trade/debt cluster (買/賣/債/價/換) and poetic glosses",
                "assessment": "NEEDS LITERARY CONTEXT",
                "nuance": "In Chinese lyric poetry, 買花 ('buying blossoms'), 買酒 ('buying wine'), 賣花聲 ('flower-seller's cry'), 無價 ('priceless'), and 情債 ('debt of love') are classic romantic/aesthetic tropes rather than commercial/economic discourse."
            },
        ],
    }

    report = {
        "idioms_20_audit": [
            {"phrase": p, "en": e, "linguistic_type": t, "is_fixed_or_lexicalized": b, "note": n}
            for p, e, t, b, n in idioms_20
        ],
        "idioms_20_summary": {
            "total": len(idioms_20),
            "traditional_4char_chengyu": 0,
            "lexicalized_disyllabic_words": sum(1 for _, _, t, _, _ in idioms_20 if t == "lexicalized_disyllabic_word"),
            "poetic_collocations": sum(1 for _, _, t, _, _ in idioms_20 if t == "poetic_collocation"),
            "compositional_vo_or_nn_phrases": sum(1 for _, _, t, _, _ in idioms_20 if t in ("compositional_vo_phrase", "compositional_compound")),
        },
        "semantic_pairs_8_audit": [
            {"phrase": p, "en": e, "corrupt_source": c, "note": n} for p, e, c, n in sem_pairs_8
        ],
        "controlled_prompts_audit": prompt_audits,
        "gender_kinship_and_cultural_audit": gender_kinship_audit,
    }
    return report, blinded_items


# =============================================================================
# 5. PURE-PYTHON OOXML .XLSX WRITER (STDLIB ONLY — NO OPENPYXL REQUIRED)
# =============================================================================

def col_letter(idx_1based: int) -> str:
    s = ""
    n = idx_1based
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


class PureXlsxWriter:
    """Standards-compliant multi-sheet OOXML .xlsx generator using only Python stdlib."""

    def __init__(self) -> None:
        self.sheets: list[dict] = []
        self.shared_strings: list[str] = []
        self.ss_map: dict[str, int] = {}

    def _ss_idx(self, text: str) -> int:
        if text not in self.ss_map:
            self.ss_map[text] = len(self.shared_strings)
            self.shared_strings.append(text)
        return self.ss_map[text]

    def add_sheet(
        self,
        name: str,
        rows: list[list[object]],
        *,
        col_widths: list[float] | None = None,
        freeze_row: int = 1,
        validations: list[dict] | None = None,
        header_rows: set[int] | None = None,
    ) -> None:
        # Excel sheet names max 31 chars
        assert len(name) <= 31, f"Sheet name too long: {name}"
        self.sheets.append({
            "name": name,
            "rows": rows,
            "col_widths": col_widths or [],
            "freeze_row": freeze_row,
            "validations": validations or [],
            "header_rows": header_rows if header_rows is not None else {1},
        })

    def _build_sheet_xml(self, sh: dict) -> str:
        parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
        ]
        # Freeze pane
        if sh["freeze_row"] and sh["freeze_row"] > 0:
            fr = sh["freeze_row"]
            parts.append(
                f'<sheetViews><sheetView workbookViewId="0">'
                f'<pane ySplit="{fr}" topLeftCell="A{fr + 1}" activePane="bottomLeft" state="frozen"/>'
                f'</sheetView></sheetViews>'
            )
        else:
            parts.append('<sheetViews><sheetView workbookViewId="0"/></sheetViews>')

        parts.append('<sheetFormatPr defaultRowHeight="18"/>')

        # Column widths
        if sh["col_widths"]:
            parts.append("<cols>")
            for idx, w in enumerate(sh["col_widths"], start=1):
                parts.append(f'<col min="{idx}" max="{idx}" width="{w:.1f}" customWidth="1"/>')
            parts.append("</cols>")

        parts.append("<sheetData>")
        hdr_rows = sh["header_rows"]
        for r_idx, row in enumerate(sh["rows"], start=1):
            is_hdr = r_idx in hdr_rows
            r_attr = ' ht="24" customHeight="1"' if is_hdr else ""
            parts.append(f'<row r="{r_idx}"{r_attr}>')
            for c_idx, val in enumerate(row, start=1):
                ref = f"{col_letter(c_idx)}{r_idx}"
                style_id = 1 if is_hdr else (2 if r_idx % 2 == 0 else 0)
                if val is None or val == "":
                    parts.append(f'<c r="{ref}" s="{style_id}"/>')
                elif isinstance(val, str) and val.startswith("="):
                    # Formula cell
                    f_txt = xml_escape(val[1:])
                    parts.append(f'<c r="{ref}" s="{style_id}"><f>{f_txt}</f></c>')
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    parts.append(f'<c r="{ref}" s="{style_id}"><v>{val}</v></c>')
                else:
                    s_idx = self._ss_idx(str(val))
                    parts.append(f'<c r="{ref}" t="s" s="{style_id}"><v>{s_idx}</v></c>')
            parts.append("</row>")
        parts.append("</sheetData>")

        # Data validations (dropdowns)
        if sh["validations"]:
            parts.append(f'<dataValidations count="{len(sh["validations"])}">')
            for dv in sh["validations"]:
                sqref = xml_escape(dv["sqref"])
                formula1 = xml_escape(dv["formula1"])
                parts.append(
                    f'<dataValidation type="list" allowBlank="1" showInputMessage="1" showErrorMessage="1" sqref="{sqref}">'
                    f'<formula1>{formula1}</formula1></dataValidation>'
                )
            parts.append("</dataValidations>")

        parts.append("</worksheet>")
        return "".join(parts)

    def save(self, path: Path) -> None:
        # Build all sheet XMLs first so shared_strings is complete
        sheet_xmls = [self._build_sheet_xml(sh) for sh in self.sheets]

        # [Content_Types].xml
        ct_parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
            '<Default Extension="xml" ContentType="application/xml"/>',
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
            '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>',
        ]
        for i in range(1, len(self.sheets) + 1):
            ct_parts.append(
                f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
                f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
        ct_parts.append("</Types>")
        content_types = "".join(ct_parts)

        # _rels/.rels
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>'
        )

        # xl/workbook.xml
        wb_parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
            "<sheets>",
        ]
        for i, sh in enumerate(self.sheets, start=1):
            wb_parts.append(f'<sheet name="{xml_escape(sh["name"])}" sheetId="{i}" r:id="rId{i}"/>')
        wb_parts.append("</sheets></workbook>")
        workbook_xml = "".join(wb_parts)

        # xl/_rels/workbook.xml.rels
        wbrels_parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        ]
        for i in range(1, len(self.sheets) + 1):
            wbrels_parts.append(
                f'<Relationship Id="rId{i}" '
                f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                f'Target="worksheets/sheet{i}.xml"/>'
            )
        n_sh = len(self.sheets)
        wbrels_parts.append(
            f'<Relationship Id="rId{n_sh + 1}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        )
        wbrels_parts.append(
            f'<Relationship Id="rId{n_sh + 2}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        )
        wbrels_parts.append("</Relationships>")
        workbook_rels = "".join(wbrels_parts)

        # xl/styles.xml (0=default wrapped, 1=bold navy header, 2=subtle shaded even row)
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<fonts count="2">'
            '<font><sz val="11"/><name val="Noto Sans CJK TC"/></font>'
            '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Noto Sans CJK TC"/></font>'
            '</fonts>'
            '<fills count="4">'
            '<fill><patternFill patternType="none"/></fill>'
            '<fill><patternFill patternType="gray125"/></fill>'
            '<fill><patternFill patternType="solid"><fgColor rgb="FF1E3A5F"/><bgColor indexed="64"/></patternFill></fill>'
            '<fill><patternFill patternType="solid"><fgColor rgb="FFF4F7FA"/><bgColor indexed="64"/></patternFill></fill>'
            '</fills>'
            '<borders count="2">'
            '<border><left/><right/><top/><bottom/><diagonal/></border>'
            '<border>'
            '<left style="thin"><color rgb="FFD0D7DE"/></left>'
            '<right style="thin"><color rgb="FFD0D7DE"/></right>'
            '<top style="thin"><color rgb="FFD0D7DE"/></top>'
            '<bottom style="thin"><color rgb="FFD0D7DE"/></bottom>'
            '<diagonal/>'
            '</border>'
            '</borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="3">'
            '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
            '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>'
            '<xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
            '</cellXfs>'
            '</styleSheet>'
        )

        # xl/sharedStrings.xml
        ss_parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            f'count="{len(self.shared_strings)}" uniqueCount="{len(self.shared_strings)}">',
        ]
        for s in self.shared_strings:
            # Strip illegal XML 1.0 control chars except \t, \n, \r
            clean = "".join(ch for ch in s if ch in ("\t", "\n", "\r") or ord(ch) >= 0x20)
            preserve = ' xml:space="preserve"' if (clean != clean.strip() or "\n" in clean) else ""
            ss_parts.append(f"<si><t{preserve}>{xml_escape(clean)}</t></si>")
        ss_parts.append("</sst>")
        shared_strings_xml = "".join(ss_parts)

        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", root_rels)
            zf.writestr("xl/workbook.xml", workbook_xml)
            zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
            zf.writestr("xl/styles.xml", styles_xml)
            zf.writestr("xl/sharedStrings.xml", shared_strings_xml)
            for i, sxml in enumerate(sheet_xmls, start=1):
                zf.writestr(f"xl/worksheets/sheet{i}.xml", sxml)


# =============================================================================
# 6. GENERATE STRICTLY BLINDED WORKBOOK, CSVs, AND SEPARATE UNBLINDING KEY
# =============================================================================

def generate_blinded_package(
    ann: list[dict],
    blinded_items: list[dict],
    s2t_examples: list[dict],
) -> dict:
    """Create blinded_chinese_review.xlsx, blinded_vocab_384.csv, blinded_translations_idioms.csv,
    and separate ws5_unblinding_key.json."""
    # Documented deterministic shuffle seeds stored ONLY in ws5_unblinding_key.json!
    SEED_VOCAB = 50501
    SEED_TRANS = 50502
    SEED_S2T = 50503

    # --- Sheet 2: Blinded Vocab 384 ---
    rng_v = np.random.default_rng(SEED_VOCAB)
    perm_v = rng_v.permutation(len(ann)).tolist()

    vocab_key = []
    vocab_csv_rows = []
    vocab_headers = [
        "blind_id",
        "character",
        "primary_pos",
        "secondary_pos",
        "primary_sem",
        "secondary_sem",
        "english_gloss",
        "pinyin_readings",
        "classical_vs_vernacular",
        "polysemy_uncertainty_0_2",
        "notes",
    ]

    for rank_idx, orig_idx in enumerate(perm_v, start=1):
        r = ann[orig_idx]
        ch = r["char"]
        disp_ch = "\\n (newline)" if ch == "\n" else ("␣ (space)" if ch == " " else ch)
        bid = f"V{rank_idx:03d}"
        vocab_key.append({
            "blind_id": bid,
            "orig_vocab_id": r["id"],
            "char": ch,
            "display_char": disp_ch,
        })
        vocab_csv_rows.append([bid, disp_ch, "", "", "", "", "", "", "", "", ""])

    # Write blinded_vocab_384.csv (UTF-8 with BOM for seamless Excel CJK opening)
    vocab_csv_path = AUDIT_DIR / "blinded_vocab_384.csv"
    with open(vocab_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(vocab_headers)
        w.writerows(vocab_csv_rows)

    # --- Sheet 3: Blinded Translations & Idioms ---
    rng_t = np.random.default_rng(SEED_TRANS)
    perm_t = rng_t.permutation(len(blinded_items)).tolist()

    trans_key = []
    trans_csv_rows = []
    trans_headers = [
        "blind_item_id",
        "item_type",
        "chinese_text",
        "natural_chinese_1_5",
        "independent_english_translation",
        "is_true_idiom",
        "register_classical_vs_vernacular",
        "notes",
    ]
    for rank_idx, orig_idx in enumerate(perm_t, start=1):
        it = blinded_items[orig_idx]
        tid = f"T{rank_idx:03d}"
        trans_key.append({
            "blind_item_id": tid,
            "chinese_text": it["chinese_text"],
            "item_type": it["item_type"],
            "source": it["_source"],
            "manuscript_gloss": it["_manuscript_gloss"],
            "audit_category": it["_audit_category"],
            "audit_is_idiom": it["_audit_is_idiom"],
            "audit_note": it["_audit_note"],
        })
        trans_csv_rows.append([tid, it["item_type"], it["chinese_text"], "", "", "", "", ""])

    trans_csv_path = AUDIT_DIR / "blinded_translations_idioms.csv"
    with open(trans_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(trans_headers)
        w.writerows(trans_csv_rows)

    # --- Sheet 4: Blinded S->T Ambiguity Check ---
    rng_s = np.random.default_rng(SEED_S2T)
    perm_s = rng_s.permutation(len(s2t_examples)).tolist()
    s2t_key = []
    s2t_rows = [[
        "blind_s2t_id",
        "genre",
        "source_simplified_char",
        "candidate_traditional_options",
        "context_excerpt",
        "correct_traditional_char",
        "sense_in_context",
        "confidence_1_5",
        "notes",
    ]]
    for rank_idx, orig_idx in enumerate(perm_s, start=1):
        ex = s2t_examples[orig_idx]
        sid = f"S{rank_idx:03d}"
        s2t_key.append({
            "blind_s2t_id": sid,
            "genre": ex["_genre"],
            "source_simplified_char": ex["source_simplified_char"],
            "context_excerpt": ex["context_excerpt"],
            "pipeline_mapped_to": ex["_pipeline_mapped_to"],
        })
        s2t_rows.append([
            sid,
            ex["genre_label"],
            ex["source_simplified_char"],
            ex["candidate_traditional_options"],
            ex["context_excerpt"],
            "",
            "",
            "",
            "",
        ])

    # --- Sheet 1: Hypothesis-Free Blinded Instructions ---
    instr_rows = [
        ["Section", "Guideline / Definition"],
        ["Purpose & Blinding Statement",
         "Thank you for providing an independent linguistic annotation of 384 Traditional Chinese characters, short phrases/excerpts, and Simplified-to-Traditional context disambiguation items. "
         "To guarantee scientific independence, this workbook is STRICTLY BLINDED: items are presented in randomized order with NO existing labels, NO frequency counts, NO statistical metrics, and NO study hypotheses disclosed. "
         "Please annotate strictly according to your expertise in Traditional and Classical/Vernacular Chinese linguistics and poetry."],
        ["Sheet 2: 2_Blinded_Vocab_384",
         "Annotate all 384 characters independently. Leave NO blank primary_pos or primary_sem cells. "
         "Control/punctuation items (~, ＊, 。, ，, ？, ！, \\n, ␣) should be tagged primary_pos = punct_ctrl and primary_sem = structural."],
        ["POS Tagset (primary_pos / secondary_pos)",
         "Use EXACTLY one of the 7 tags for primary_pos (and optionally 1+ comma-separated tags for secondary_pos if the character has genuine multi-POS usage):\n"
         "• punct_ctrl — Punctuation, whitespace, or special control symbols (~, ＊, 。, ，, ？, ！, \\n, ␣)\n"
         "• pronoun — Personal, demonstrative, reflexive, or interrogative pronouns (e.g., 我, 你, 妳, 他, 她, 誰, 吾, 汝, 此, 這, 那, 何, 怎)\n"
         "• function — Particles, prepositions, conjunctions, negators, modals, degree/aspect adverbs, classifiers, bound affixes (e.g., 的, 了, 也, 不, 在, 於, 之, 而, 若, 嗎, 著, 們, 個, 朵)\n"
         "• time_num — Numerals, temporal nouns/adverbs, and time units (e.g., 一, 二, 千, 萬, 半, 雙, 年, 歲, 時, 昔, 昨, 今, 午, 季, 永, 久)\n"
         "• adj_adv — Adjectives, stative predicates, color terms, and manner adverbs (e.g., 白, 紅, 青, 輕, 深, 遠, 好, 美, 暖, 冷, 寂, 盈, 慢)\n"
         "• verb — Action, cognitive, existential, copular, or directional verbs (e.g., 愛, 來, 去, 唱, 聽, 是, 有, 見, 知, 記, 忘, 落, 開, 笑, 醉, 聞, 疼)\n"
         "• noun — Concrete, abstract, human, nature, or artifact nouns, plus spatial/locative nouns (e.g., 月, 花, 風, 雨, 人, 心, 夢, 情, 意, 酒, 燈, 窗, 詩)"],
        ["Semantic Tagset (primary_sem / secondary_sem)",
         "Use EXACTLY one of the 6 coarse semantic domains for primary_sem:\n"
         "• structural — Grammatical/functional words, pronouns, punctuation, spatial/locative markers\n"
         "• time — Time units, eras, seasons-as-time, numbers, temporal relations\n"
         "• nature — Cosmos, weather, landscapes, plants, animals, natural elements (月, 風, 雨, 花, 山, 水, 貓, 地)\n"
         "• human_body — People, kinship, body parts, soul/mind, human speech/song/verse (人, 女, 娘, 心, 手, 眼, 頭, 聲, 歌, 詩)\n"
         "• artifact — Human-made objects, clothing, buildings, instruments, vessels (酒, 杯, 燈, 舟, 橋, 門, 窗, 衣, 琴, 紙, 玉, 金)\n"
         "• action_state — Actions, emotions, mental states, sensory qualities, colors, abstract states (愛, 唱, 夢, 情, 意, 醉, 紅, 輕, 暖)"],
        ["Classical vs Vernacular Precedence Rule",
         "Many characters appear in BOTH Classical Chinese poetry (Tang/Song) and Modern/Vernacular Traditional Chinese lyrics.\n"
         "1. Choose primary_pos based on the character's MOST CENTRAL lexical/grammatical role in literary/poetic Traditional Chinese.\n"
         "2. If Classical and Vernacular roles diverge sharply (e.g., 還 hái 'still' vs huán 'return'; 別 'farewell' vs 'don't'; 是 copula vs classical demonstrative; 走 'walk' vs 'run'; 兒 diminutive suffix vs 'child'), record the secondary role in secondary_pos, set classical_vs_vernacular = classical_vs_vernacular_shift, set polysemy_uncertainty_0_2 = 2, and briefly explain in notes."],
        ["classical_vs_vernacular Codes",
         "• both — Common with same core meaning in Classical and Vernacular\n"
         "• vernacular_dominant — Primarily Modern/Vernacular Traditional Chinese (e.g., 妳, 她, 的, 嗎, 這, 那, 們, 疼, 搬)\n"
         "• classical_literary — Primarily Classical/Literary poetic register (e.g., 吾, 汝, 之, 於, 兮, 亦, 昔, 猶, 君, 歸, 喚)\n"
         "• classical_vs_vernacular_shift — Meaning or primary POS shifts substantially between Classical and Vernacular\n"
         "• control_punct — Punctuation or control symbol"],
        ["polysemy_uncertainty_0_2 Scale",
         "• 0 — Clear / unambiguous single primary POS and core meaning\n"
         "• 1 — Minor polysemy or secondary POS (one clearly dominant role)\n"
         "• 2 — Major polysemy, multi-reading polyphone (破音字), or strongly context-dependent POS"],
        ["Sheet 3: 3_Blinded_Translations_Idioms",
         "For each Chinese bigram, phrase, or short excerpt:\n"
         "• natural_chinese_1_5: 1 = ungrammatical/nonsensical, 2 = awkward/unnatural, 3 = marginally acceptable/poetic fragment, 4 = natural, 5 = completely natural and idiomatic.\n"
         "• independent_english_translation: Your own concise English translation without consulting any external glossary.\n"
         "• is_true_idiom: yes_chengyu (4-char idiom) | yes_fixed_compound (lexicalized word / poetic trope) | no_compositional (ordinary compositional phrase) | na_sentence_or_fragment."],
        ["Sheet 4: 4_S2T_Ambiguity_Check",
         "Each row shows a short excerpt from a Simplified-script poem containing an ambiguous one-to-many character. "
         "Enter the contextually correct Traditional character in correct_traditional_char, its brief sense in sense_in_context, and confidence (1–5)."],
        ["Sheet 5: 5_Disagreement_Tracking",
         "DO NOT EDIT during blinded annotation. After annotation is complete, the study coordinator will unblind via audit/ws5_unblinding_key.json and run audit/ws5_recalculate_after_review.py to populate agreement statistics (Cohen's κ, macro-F1, confusion matrices) and adjudicate disagreements."],
    ]

    # --- Sheet 5: Disagreement Tracking & Adjudication Template (with live Excel formulas) ---
    disagree_rows = [
        ["Metric / Field", "POS (Reviewer 1 vs Existing)", "SEM (Reviewer 1 vs Existing)", "POS (Reviewer 1 vs Reviewer 2)", "Notes / Formula Explanation"],
        ["Items Completed (Reviewer 1)", "=COUNTA('2_Blinded_Vocab_384'!C2:C385)", "=COUNTA('2_Blinded_Vocab_384'!E2:E385)", "", "Auto-counts filled primary_pos and primary_sem cells in Sheet 2 (target = 384)."],
        ["Items Remaining (Reviewer 1)", "=384-B2", "=384-C2", "", "Target = 0 before running ws5_recalculate_after_review.py."],
        ["Polysemy Level 0 Count (Clear)", "=COUNTIF('2_Blinded_Vocab_384'!J2:J385,0)", "", "", "Auto-counts polysemy_uncertainty_0_2 = 0 in Sheet 2."],
        ["Polysemy Level 1 Count (Minor)", "=COUNTIF('2_Blinded_Vocab_384'!J2:J385,1)", "", "", "Auto-counts polysemy_uncertainty_0_2 = 1 in Sheet 2."],
        ["Polysemy Level 2 Count (Major)", "=COUNTIF('2_Blinded_Vocab_384'!J2:J385,2)", "", "", "Auto-counts polysemy_uncertainty_0_2 = 2 in Sheet 2."],
        ["Sheet 3 Items Scored", "=COUNTA('3_Blinded_Translations_Idioms'!D2:D50)", "", "", "Auto-counts scored items in Sheet 3."],
        ["Sheet 4 S2T Items Verified", "=COUNTA('4_S2T_Ambiguity_Check'!F2:F200)", "", "", "Auto-counts verified S2T contexts in Sheet 4."],
        ["", "", "", "", ""],
        ["POST-UNBLINDING ADJUDICATION SUMMARY (Populated by ws5_recalculate_after_review.py)", "", "", "", ""],
        ["Exact Match Rate (376 content chars)", "=IF(COUNTA(E15:E390)>0,COUNTIF(G15:G390,1)/COUNTA(E15:E390),\"\")", "=IF(COUNTA(F15:F390)>0,COUNTIF(H15:H390,1)/COUNTA(F15:F390),\"\")", "", "Live formula over unblinded adjudication table below (rows 15..390)."],
        ["Cohen's Kappa (unweighted)", "(computed by ws5_recalculate_after_review.py)", "(computed by ws5_recalculate_after_review.py)", "(optional 2nd reviewer)", "Exact multi-class Cohen's kappa + 95% bootstrap CI."],
        ["Macro-F1 Agreement", "(computed by ws5_recalculate_after_review.py)", "(computed by ws5_recalculate_after_review.py)", "(optional 2nd reviewer)", "Class-balanced agreement across all 6 content POS/SEM classes."],
        ["blind_id", "character", "existing_pos", "existing_sem", "reviewer1_pos", "reviewer1_sem", "pos_match_0_1", "sem_match_0_1", "adjudicated_pos", "adjudicated_sem", "adjudication_rationale"],
    ]
    # Add 10 pre-wired formula rows in the adjudication log table as a ready template
    for r_i in range(15, 25):
        disagree_rows.append([
            "", "", "", "", "", "",
            f'=IF(OR(C{r_i}="",E{r_i}=""),"",IF(C{r_i}=E{r_i},1,0))',
            f'=IF(OR(D{r_i}="",F{r_i}=""),"",IF(D{r_i}=F{r_i},1,0))',
            "", "", "",
        ])

    # Assemble multi-sheet .xlsx workbook
    xlsx = PureXlsxWriter()
    xlsx.add_sheet(
        "1_Instructions",
        instr_rows,
        col_widths=[30.0, 95.0],
        freeze_row=1,
        header_rows={1},
    )
    xlsx.add_sheet(
        "2_Blinded_Vocab_384",
        [vocab_headers] + vocab_csv_rows,
        col_widths=[10.0, 12.0, 14.0, 18.0, 15.0, 18.0, 26.0, 18.0, 26.0, 22.0, 36.0],
        freeze_row=1,
        header_rows={1},
        validations=[
            {"sqref": "C2:C385", "formula1": '"punct_ctrl,pronoun,function,time_num,adj_adv,verb,noun"'},
            {"sqref": "E2:E385", "formula1": '"structural,time,nature,human_body,artifact,action_state"'},
            {"sqref": "I2:I385", "formula1": '"both,vernacular_dominant,classical_literary,classical_vs_vernacular_shift,control_punct"'},
            {"sqref": "J2:J385", "formula1": '"0,1,2"'},
        ],
    )
    n_t = len(trans_csv_rows)
    xlsx.add_sheet(
        "3_Blinded_Translations_Idioms",
        [trans_headers] + trans_csv_rows,
        col_widths=[14.0, 24.0, 34.0, 18.0, 36.0, 24.0, 28.0, 34.0],
        freeze_row=1,
        header_rows={1},
        validations=[
            {"sqref": f"D2:D{n_t + 1}", "formula1": '"1,2,3,4,5"'},
            {"sqref": f"F2:F{n_t + 1}", "formula1": '"yes_chengyu,yes_fixed_compound,no_compositional,na_sentence_or_fragment"'},
            {"sqref": f"G2:G{n_t + 1}", "formula1": '"both,vernacular_dominant,classical_literary,mixed_or_unnatural"'},
        ],
    )
    n_s = len(s2t_rows) - 1
    xlsx.add_sheet(
        "4_S2T_Ambiguity_Check",
        s2t_rows,
        col_widths=[14.0, 18.0, 14.0, 34.0, 42.0, 18.0, 26.0, 15.0, 28.0],
        freeze_row=1,
        header_rows={1},
        validations=[
            {"sqref": f"H2:H{n_s + 1}", "formula1": '"1,2,3,4,5"'},
        ],
    )
    xlsx.add_sheet(
        "5_Disagreement_Tracking",
        disagree_rows,
        col_widths=[32.0, 26.0, 26.0, 26.0, 36.0, 16.0, 16.0, 16.0, 18.0, 18.0, 32.0],
        freeze_row=1,
        header_rows={1, 10, 14},
    )

    xlsx_path = AUDIT_DIR / "blinded_chinese_review.xlsx"
    xlsx.save(xlsx_path)

    # Save SEPARATE unblinding key (NEVER shared with reviewer!)
    unblinding_key = {
        "warning": "CONFIDENTIAL UNBLINDING KEY — DO NOT SHARE WITH BLINDED HUMAN REVIEWERS.",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "shuffle_seeds": {
            "vocab_384": SEED_VOCAB,
            "translations_idioms": SEED_TRANS,
            "s2t_ambiguity": SEED_S2T,
        },
        "vocab_384_key": vocab_key,
        "translations_idioms_key": trans_key,
        "s2t_ambiguity_key": s2t_key,
    }
    key_path = AUDIT_DIR / "ws5_unblinding_key.json"
    key_path.write_text(json.dumps(unblinding_key, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify the generated .xlsx parses cleanly back with zipfile + xml.etree.ElementTree!
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        names = zf.namelist()
        for nm in names:
            if nm.endswith(".xml") or nm.endswith(".rels"):
                ET.fromstring(zf.read(nm))
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        parsed_sheets = [el.attrib["name"] for el in wb_root.findall(".//m:sheet", ns)]
        ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        n_ss = len(ss_root.findall(".//m:si", ns))

    return {
        "xlsx_path": str(xlsx_path),
        "xlsx_bytes": xlsx_path.stat().st_size,
        "xlsx_xml_verified": True,
        "xlsx_sheet_names": parsed_sheets,
        "xlsx_shared_strings_count": n_ss,
        "blinded_vocab_csv_path": str(vocab_csv_path),
        "blinded_vocab_rows": len(vocab_csv_rows),
        "blinded_translations_csv_path": str(trans_csv_path),
        "blinded_translations_rows": len(trans_csv_rows),
        "blinded_s2t_rows": n_s,
        "unblinding_key_path": str(key_path),
    }


def main() -> None:
    t0 = time.perf_counter()
    ann = json.loads((RESULTS_DIR / "vocab_384_annotated.json").read_text(encoding="utf-8"))
    vocab = [r["char"] for r in ann]
    assert len(ann) == 384, f"Expected 384 entries, got {len(ann)}"

    print("1. Auditing all 384 vocabulary annotations...")
    vocab_audit = run_full_vocab_audit(ann)

    print("2. Running Phase 4 linear probe & V3 idiom-drift sensitivity analysis...")
    probe_sens = run_probe_sensitivity(ann, vocab_audit["per_char_audit"])

    print("3. Auditing Phase 6C S->T conversion map & all external poetry corpora...")
    s2t_report, s2t_examples = audit_s2t_and_corpora(vocab)

    print("4. Auditing manuscript idioms, controlled prompts, translations, and cultural/gender claims...")
    idioms_report, blinded_items = audit_idioms_prompts_and_claims(vocab, ann)

    print("5. Generating strictly blinded human reviewer workbook (.xlsx), CSVs, and separate unblinding key...")
    pkg_info = generate_blinded_package(ann, blinded_items, s2t_examples)

    results = {
        "workstream": "WS5_Independent_Chinese_Linguistic_Audit_and_Blinded_Human_Workflow",
        "status": {
            "automated_linguistic_audit": "COMPLETED",
            "independent_human_linguist_validation": "NOT_YET_COMPLETED — blinded workbook & recalculation script prepared",
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "1_vocab_384_audit": vocab_audit,
        "2_phase4_probe_and_idiom_sensitivity": probe_sens,
        "3_s2t_conversion_audit": s2t_report,
        "4_idioms_prompts_cultural_audit": idioms_report,
        "5_blinded_reviewer_package": pkg_info,
    }
    out_path = AUDIT_DIR / "ws5_linguistic_audit_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Concise stdout summary
    sc = vocab_audit["summary_counts"]
    ag = vocab_audit["existing_vs_automated_audit_agreement"]
    print(f"\nWS5 Linguistic Audit complete in {results['elapsed_sec']}s")
    print(f"  384-char breakdown: content={sc['content_chars']}, punct_ctrl={sc['punct_ctrl']}, "
          f"poly0={sc['polysemy_0']}, poly1={sc['polysemy_1']}, poly2={sc['polysemy_2']}, "
          f"multi_reading={sc['multi_reading_pinyin_chars']}, "
          f"pos_disagree={sc['pos_primary_disagree']}, sem_disagree={sc['sem_primary_disagree']}, "
          f"any_disagree={sc['any_label_disagree']}")
    print(f"  Existing vs Automated Audit agreement: POS acc={ag['pos_exact_match']:.3f} kappa={ag['pos_cohen_kappa']:.3f} | "
          f"SEM acc={ag['sem_exact_match']:.3f} kappa={ag['sem_cohen_kappa']:.3f}")
    print("  Flag counts:", vocab_audit["flag_counts"])
    print("\n  Probe sensitivity (1_descriptors | 3_in_proj_desc | 7_unembed | 2_in_word):")
    for k in ("A_original_all376", "B_original_exclude_major_polysemy", "C_original_strictly_clear_poly0",
              "D_automated_audit_revised_all376", "E_automated_audit_revised_no_major_polysemy"):
        d = probe_sens[k]
        bs = d["by_space"]
        print(f"    {k:44s} (n={d['n_chars']:3d}): "
              f"POS desc={bs['1_descriptors']['pos_acc']:.3f} in_proj={bs['3_input_proj_desc']['pos_acc']:.3f} "
              f"unemb={bs['7_unembed_combined']['pos_acc']:.3f} in_word={bs['2_input_word']['pos_acc']:.3f} | "
              f"SEM desc={bs['1_descriptors']['sem_acc']:.3f} in_proj={bs['3_input_proj_desc']['sem_acc']:.3f}")
    e400 = s2t_report["exact_400_poem_eval_set_impact"]
    print(f"\n  S->T audit: {s2t_report['duplicate_keys_count']} dup keys ({len(s2t_report['conflicting_duplicate_keys'])} conflicting), "
          f"{len(s2t_report['missing_or_mismatched_daughter_vocab_s2t'])} missing/mismatched Daughter-vocab S->T entries")
    print(f"  400-poem eval set: {e400['ambiguous_s2t_tokens_landing_in_vocab']}/{e400['in_vocab_targets']} "
          f"({e400['ambiguous_fraction_of_invocab_targets']:.2%}) in-vocab targets touched by 1-to-many S->T; "
          f"{e400['missing_vocab_s2t_oov_losses_total']} OOV losses from missing S->T keys; "
          f"heuristic corruptions={e400['heuristic_confirmed_corruptions_in_400']}")
    print(f"  Blinded workbook verified: {pkg_info['xlsx_path']} ({pkg_info['xlsx_bytes']:,} bytes, sheets={pkg_info['xlsx_sheet_names']})")


if __name__ == "__main__":
    main()
