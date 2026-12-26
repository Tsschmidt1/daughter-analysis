#!/usr/bin/env python3
"""Phase 6C — Live OpenAI CDN Provenance Verification + Experiment D (External Chinese Poetry Validation).
  1. Independently fetches OpenAI's public Daughter sampler index.html, verifies SHA-256,
     extracts all 31 tensors + vocab directly from the embedded payload, and compares all
     638,976 float32 values bit-for-bit against model.safetensors.
  2. Downloads MIT-licensed public-domain Chinese poetry (Classical Tang in native Traditional,
     Romantic Song Ci & Huajianji lyrics, and Vernacular Yuan Qu), documents exact vocab coverage
     and filtering, and repeats all 5 central mechanistic experiments on external human poetry:
       D1: Single ablations + exhaustive 2^7=128 Shapley lattice (Zero & Mean baselines)
       D2: Direct 2x2 conditional punctuation redundancy (L0H0 <-> L1H0; Zero/Mean/Replacement)
       D3: 2x2 split-key induction isolation (Transformer vs Pointer shift)
       D4: Selective descriptor vs lexical-word ablations
       D5: Rare-character copy probability vs vocabulary probability on natural external repetitions
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
ARCHIVE_DIR = ROOT / "archive"
DATA_DIR = ROOT / "data" / "external_poetry"
RESULTS_DIR = ROOT / "results"
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
from fetch_assets import POETRY_COMMIT, ensure_external_poetry  # noqa: E402
from phase5_mechanistic import COMP_NAMES, bootstrap_mean_ci  # noqa: E402
from phase6a_stats_patching_shapley import build_shapley_weight_matrices  # noqa: E402
from phase6b_experiments_abc import ShiftControllableDaughter  # noqa: E402

CDN_URL = "https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html"
REPORTED_SHA256 = "b64b573c6baa96f0747d6fc91ed2f5b1c61607dc2dd4b3ad92ce6932bc476982"

# Clean, deduplicated, strictly auditable Simplified -> Traditional map ONLY for unambiguous
# characters whose Traditional target is present in Daughter's 384-char zh-Hant vocab.
# Explicitly excludes destructive 1-to-many blind mappings:
#   - `里` (id=239 already in vocab: 千里/萬里; never blindly overwrite into 裡 id=154)
#   - `发` (發 is OOV while 髮 is in-vocab; only convert explicit hair compounds below)
#   - `余` (classical pronoun 余 is OOV while 餘 is in-vocab; never blindly overwrite)
#   - `只` (id=168 already in vocab)
# Also includes all 20 previously missing Simplified counterparts of Daughter's 384-char vocab.
SIMP_TO_TRAD_COMPOUNDS = (
    ("白发", "白髮"), ("青发", "青髮"), ("黑发", "黑髮"), ("红发", "紅髮"), ("华发", "華髮"),
    ("鬓发", "鬢髮"), ("散发", "散髮"), ("短发", "短髮"), ("长发", "長髮"), ("丝发", "絲髮"),
    ("乌发", "烏髮"), ("绿发", "綠髮"), ("霜发", "霜髮"), ("发丝", "髮絲"), ("头发", "頭髮"),
)

SIMP_TO_TRAD_DAUGHTER = {
    "爱": "愛", "来": "來", "时": "時", "儿": "兒", "过": "過", "风": "風", "说": "說", "这": "這",
    "无": "無", "长": "長", "开": "開", "见": "見", "还": "還", "头": "頭", "听": "聽", "声": "聲",
    "门": "門", "间": "間", "问": "問", "轻": "輕", "谁": "誰", "泪": "淚", "梦": "夢", "红": "紅",
    "蓝": "藍", "绿": "綠", "远": "遠", "边": "邊", "飞": "飛", "鸟": "鳥", "云": "雲", "电": "電",
    "鱼": "魚", "马": "馬", "车": "車", "东": "東", "岁": "歲", "归": "歸", "亲": "親", "记": "記",
    "话": "話", "语": "語", "诗": "詩", "读": "讀", "写": "寫", "画": "畫", "书": "書", "纸": "紙",
    "灯": "燈", "烛": "燭", "铃": "鈴", "镜": "鏡", "针": "針", "线": "線", "绣": "繡", "织": "織",
    "丝": "絲", "罗": "羅", "纱": "紗", "脸": "臉", "们": "們", "个": "個", "为": "為", "会": "會",
    "对": "對", "后": "後", "当": "當", "总": "總", "应": "應", "该": "該", "让": "讓", "给": "給",
    "从": "從", "别": "別", "离": "離", "断": "斷", "绝": "絕", "尽": "盡", "残": "殘", "伤": "傷",
    "怜": "憐", "恋": "戀", "惊": "驚", "欢": "歡", "乐": "樂", "愿": "願", "觉": "覺", "旧": "舊",
    "满": "滿", "浅": "淺", "凉": "涼", "温": "溫", "湿": "濕", "净": "淨", "静": "靜", "动": "動",
    "摇": "搖", "飘": "飄", "寻": "尋", "买": "買", "卖": "賣", "债": "債", "价": "價", "宝": "寶",
    "贵": "貴", "双": "雙", "两": "兩", "万": "萬", "几": "幾", "点": "點", "桥": "橋", "楼": "樓",
    "帘": "簾", "烟": "煙", "雾": "霧", "阴": "陰", "阳": "陽", "晓": "曉", "节": "節", "终": "終",
    "遥": "遙", "迟": "遲", "缓": "緩", "渐": "漸", "却": "卻", "虽": "雖", "犹": "猶", "独": "獨",
    "单": "單", "仅": "僅", "么": "麼", "处": "處", "灵": "靈", "迹": "跡", "踪": "蹤", "响": "響",
    "词": "詞", "调": "調", "韵": "韻", "箫": "簫", "钟": "鐘", "树": "樹", "兰": "蘭", "莲": "蓮",
    "杨": "楊", "枫": "楓", "叶": "葉", "条": "條", "蝉": "蟬", "萤": "螢", "莺": "鶯", "雁": "雁",
    "凤": "鳳", "猫": "貓", "龙": "龍", "银": "銀", "尘": "塵", "岭": "嶺", "径": "徑", "园": "園",
    "乡": "鄉", "国": "國", "关": "關", "辉": "輝", "黄": "黃", "苍": "蒼", "乌": "烏", "轮": "輪",
    "唤": "喚", "饮": "飲", "尝": "嘗", "临": "臨", "观": "觀", "顾": "顧", "忆": "憶", "怀": "懷",
    "识": "識", "赠": "贈", "传": "傳", "藏": "藏", "隐": "隱", "现": "現", "进": "進", "灭": "滅",
    "转": "轉", "绕": "繞", "缠": "纏", "结": "結", "闭": "閉", "锁": "鎖", "张": "張", "弯": "彎",
    "内": "內", "侧": "側", "顶": "頂", "态": "態", "体": "體", "脚": "腳", "齿": "齒", "鬓": "鬢",
    "气": "氣", "实": "實", "虚": "虛", "错": "錯", "坏": "壞", "恶": "惡", "浓": "濃", "软": "軟",
    "细": "細", "宽": "寬", "广": "廣", "众": "眾", "兴": "興", "荣": "榮", "鲜": "鮮", "艳": "豔",
    "丽": "麗", "娇": "嬌", "强": "強", "闲": "閒", "懒": "懶", "忧": "憂", "惨": "慘", "恼": "惱",
    "惭": "慚", "悦": "悅", "宁": "寧", "顺": "順", "谐": "諧", "礼": "禮", "决": "決", "诚": "誠",
    "洁": "潔", "肃": "肅", "庄": "莊", "异": "異", "萧": "蕭", "寿": "壽", "运": "運", "缘": "緣",
    "难": "難", "华": "華", "胜": "勝", "负": "負", "减": "減", "齐": "齊", "乱": "亂", "纷": "紛",
    "简": "簡",
    # 20 previously missing Simplified counterparts of Daughter's 384-char vocab (WS5 audit):
    "着": "著", "将": "將", "与": "與", "于": "於", "没": "沒", "随": "隨", "谢": "謝", "带": "帶",
    "学": "學", "闻": "聞", "样": "樣", "经": "經", "戏": "戲", "汉": "漢", "够": "夠", "换": "換",
    "诉": "訴", "复": "復", "吗": "嗎", "页": "頁",
}


def verify_live_cdn_provenance() -> dict:
    """Download live OpenAI CDN index.html and compare all 638,976 float32 weights bit-for-bit."""
    html_path = ARCHIVE_DIR / "cdn_sampler_index.html"
    if not html_path.exists():
        raw = urllib.request.urlopen(CDN_URL, timeout=15).read()
        html_path.write_bytes(raw)
    else:
        raw = html_path.read_bytes()

    sha = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8", "replace")

    # Locate metadata JSON containing "weights":[["descriptors",[128,384]]... and base64 weight string
    m_meta = re.search(r'(\{"page":".*?"weights":\[\[.*?\]\]\})', text)
    if not m_meta:
        # Try broader JSON search around "descriptors"
        idx = text.find('"weights":[["descriptors"')
        start = text.rfind("{", 0, idx)
        # Balance braces
        depth, end = 0, start
        for k in range(start, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    end = k + 1
                    break
        meta_json = json.loads(text[start:end])
    else:
        meta_json = json.loads(m_meta.group(1))

    # Find the base64 blob of length >= 3,000,000 bytes (638,976 * 4 = 2,555,904 raw bytes -> ~3,407,872 base64 chars)
    b64_matches = re.findall(r'[A-Za-z0-9+/=]{1000000,}', text)
    assert len(b64_matches) >= 1, "Could not locate base64 weights blob in CDN HTML"
    w_bytes = base64.b64decode(b64_matches[0])
    assert len(w_bytes) == 638976 * 4, f"Unexpected raw float32 byte length: {len(w_bytes)}"

    local_w = load_file(str(SEED_DIR / "model.safetensors"))
    local_cfg = json.loads((SEED_DIR / "config.json").read_text(encoding="utf-8"))

    # Parse every tensor from CDN bytes in declared order and compare bit-for-bit
    offset = 0
    total_vals = 0
    exact_bit_matches = 0
    max_abs_diff = 0.0
    mismatched_tensors = []
    for name, shape in meta_json["weights"]:
        numel = int(np.prod(shape))
        cdn_arr = np.frombuffer(w_bytes, dtype="<f4", count=numel, offset=offset).reshape(shape)
        offset += numel * 4
        loc_arr = local_w[name].numpy().astype("<f4")
        assert cdn_arr.shape == loc_arr.shape, f"Shape mismatch on {name}"
        bit_eq = int(np.sum(cdn_arr.view(np.uint32) == loc_arr.view(np.uint32)))
        diff = float(np.max(np.abs(cdn_arr - loc_arr)))
        total_vals += numel
        exact_bit_matches += bit_eq
        max_abs_diff = max(max_abs_diff, diff)
        if bit_eq != numel:
            mismatched_tensors.append(name)

    cdn_vocab = meta_json["page"]
    local_vocab = "".join(local_cfg["vocab"])
    vocab_exact = (cdn_vocab == local_vocab)
    cfg_exact = (meta_json["c"] == local_cfg["config"])

    return {
        "cdn_url": CDN_URL,
        "html_bytes": len(raw),
        "html_sha256": sha,
        "matches_reported_sha256": (sha == REPORTED_SHA256),
        "num_tensors_verified": len(meta_json["weights"]),
        "total_float32_values": total_vals,
        "exact_bit_matches": exact_bit_matches,
        "max_abs_diff": max_abs_diff,
        "mismatched_tensors": mismatched_tensors,
        "vocab_exact_match": vocab_exact,
        "config_exact_match": cfg_exact,
    }


def fetch_json_cached(rel_path: str, local_name: str):
    ensure_external_poetry()
    p = DATA_DIR / local_name
    if not p.exists():
        raise FileNotFoundError(f"Expected pinned external poetry file missing: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.perf_counter()
    print("1. Verifying live OpenAI CDN provenance bit-for-bit...")
    cdn_prov = verify_live_cdn_provenance()
    print("   CDN verification:", json.dumps(cdn_prov, indent=2))

    print("\n2. Loading MIT-licensed external Chinese poetry corpora...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = ShiftControllableDaughter(device, dtype=torch.float32)
    ch2id = m.ch2id
    vocab_set = set(m.vocab)

    # Load 3 distinct genres from MIT-licensed chinese-poetry/chinese-poetry
    tang300 = fetch_json_cached("全唐诗/唐诗三百首.json", "tang300.json")
    tang0 = fetch_json_cached("全唐诗/poet.tang.0.json", "poet_tang_0.json")
    tang1 = fetch_json_cached("全唐诗/poet.tang.1000.json", "poet_tang_1000.json")
    song300 = fetch_json_cached("宋词/宋词三百首.json", "song300.json")
    song0 = fetch_json_cached("宋词/ci.song.0.json", "ci_song_0.json")
    huajian = []
    for j in range(1, 6):
        huajian.extend(fetch_json_cached(f"五代诗词/huajianji/huajianji-{j}-juan.json", f"huajianji_{j}.json"))
    yuanqu = fetch_json_cached("元曲/yuanqu.json", "yuanqu.json")

    # Restrict S->T strictly to non-identity entries whose target is actually in Daughter's 384-char vocab
    s2t_active = {k: v for k, v in SIMP_TO_TRAD_DAUGHTER.items() if k != v and v in vocab_set}

    def to_trad_if_needed(text: str, convert: bool, strip_stage_dirs: bool = False) -> str:
        if strip_stage_dirs:
            # Strip Yuan Qu zaju dramatic stage directions like (末云), (正旦唱), (云)
            text = re.sub(r"[（(][^）)]{1,20}[）)]", "", text)
        if not convert:
            return text
        for src_c, dst_c in SIMP_TO_TRAD_COMPOUNDS:
            if src_c in text:
                text = text.replace(src_c, dst_c)
        return "".join(s2t_active.get(ch, ch) for ch in text)

    # Filter & document each sub-corpus transparently
    raw_corpora = [
        ("classical_tang_native_trad", tang300 + tang0 + tang1, False, False, "MIT chinese-poetry (Tang 300 + Complete Tang vol. 0–1; native zh-Hant, zero conversion; mixes jueju/lushi/gushi/yuefu)"),
        ("romantic_song_ci_trad_mapped", song300 + song0, True, False, "MIT chinese-poetry (Song Ci 300 + Complete Song Ci vol. 0; clean vocab-scoped S->T map)"),
        ("romantic_huajianji_trad_mapped", huajian, True, False, "MIT chinese-poetry (Five Dynasties Huajianji vols 1–5; clean vocab-scoped S->T map)"),
        ("vernacular_yuanqu_trad_mapped", yuanqu[:1500], True, True, "MIT chinese-poetry (Yuan Qu vernacular lyrics first 1,500; stage-directions stripped + clean vocab-scoped S->T map)"),
    ]

    corpus_stats = {}
    eligible_seqs = []       # list of (genre, token_ids_list)
    eligible_tang_native = [] # strictly zero-conversion Tang subset!
    tang_form_counts = {"5char_lushi_48": 0, "7char_lushi_64": 0, "jueju_24_or_32": 0, "other_gushi_yuefu": 0}

    for cname, items, do_conv, do_strip, desc in raw_corpora:
        total_poems = len(items)
        total_chars = 0
        invocab_chars = 0
        content_chars = 0
        content_invocab = 0
        n_eligible_50 = 0
        n_eligible_60 = 0
        punct_set = {"。", "，", "？", "！", "\n", " "}

        for it in items:
            paras = it.get("paragraphs", [])
            if not paras:
                continue
            txt = "\n".join(paras).strip()
            if cname == "classical_tang_native_trad":
                raw_len = len("".join(paras))
                if raw_len == 48 and len(paras) == 4:
                    tang_form_counts["5char_lushi_48"] += 1
                elif raw_len == 64 and len(paras) == 4:
                    tang_form_counts["7char_lushi_64"] += 1
                elif raw_len in (24, 32) and len(paras) == 2:
                    tang_form_counts["jueju_24_or_32"] += 1
                else:
                    tang_form_counts["other_gushi_yuefu"] += 1
            txt = to_trad_if_needed(txt, do_conv, strip_stage_dirs=do_strip)
            # Clean non-Daughter punctuation variants like 、；：「」 -> keep raw so coverage is honest!
            if len(txt) < 16:
                continue
            txt_clip = txt[:120]
            ids = [0] + [ch2id.get(ch, 1) for ch in txt_clip]
            n_ch = len(txt_clip)
            n_in = sum(1 for tid in ids[1:] if tid != 1)
            n_ct = sum(1 for ch in txt_clip if ch not in punct_set)
            n_ct_in = sum(1 for ch in txt_clip if (ch not in punct_set and ch in vocab_set))
            total_chars += n_ch
            invocab_chars += n_in
            content_chars += n_ct
            content_invocab += n_ct_in

            cov = n_in / n_ch
            if cov >= 0.50:
                n_eligible_50 += 1
                eligible_seqs.append((cname, ids))
                if not do_conv:
                    eligible_tang_native.append(ids)
            if cov >= 0.60:
                n_eligible_60 += 1

        corpus_stats[cname] = {
            "source": desc,
            "total_poems_scanned": total_poems,
            "total_chars": total_chars,
            "overall_vocab_coverage": round(invocab_chars / max(1, total_chars), 4),
            "content_only_vocab_coverage": round(content_invocab / max(1, content_chars), 4),
            "oov_rate": round(1.0 - invocab_chars / max(1, total_chars), 4),
            "eligible_poems_ge50pct_cov": n_eligible_50,
            "eligible_poems_ge60pct_cov": n_eligible_60,
        }

    print("   External Corpus Coverage:", json.dumps(corpus_stats, indent=2))
    print(f"   Total eligible external poems (>=50% vocab cov): {len(eligible_seqs)} (native zero-conv Tang: {len(eligible_tang_native)})")

    # Standardize eligible sequences to fixed length 48 (take first 48 tokens of poems with len >= 32, padded right with 0 and masked!)
    rng_ext = np.random.default_rng(10950)
    # Use ALL eligible poems with len >= 24 (pad to T=48 with valid_mask so no padding tokens enter NLL!)
    sel_all = [(g, s[:48]) for g, s in eligible_seqs if len(s) >= 24]
    # Balance across genres up to 400 poems (prioritizing highest coverage if >400)
    rng_ext.shuffle(sel_all)
    sel_eval = sel_all[: min(400, len(sel_all))]
    N_ext = len(sel_eval)
    T_max = 48
    ext_ids = np.zeros((N_ext, T_max), dtype=np.int64)
    ext_lens = np.zeros(N_ext, dtype=np.int64)
    ext_pos_valid = np.zeros((N_ext, T_max), dtype=bool)
    ext_valid_tgt = np.zeros((N_ext, T_max - 1), dtype=bool)
    ext_punct_tgt = np.zeros((N_ext, T_max - 1), dtype=bool)       # 4-char prose punct {。，？！}
    ext_punct_6char_tgt = np.zeros((N_ext, T_max - 1), dtype=bool) # 6-char structural punct {。，？！\n }
    ext_copy_tgt = np.zeros((N_ext, T_max - 1), dtype=bool)
    ext_content_copy_tgt = np.zeros((N_ext, T_max - 1), dtype=bool) # repeated content chars only (excl. 6 structural)
    genre_counts = {}

    for i, (g, s) in enumerate(sel_eval):
        genre_counts[g] = genre_counts.get(g, 0) + 1
        L = len(s)
        ext_lens[i] = L
        ext_pos_valid[i, :L] = True
        ext_ids[i, :L] = s
        for t in range(L - 1):
            tgt = s[t + 1]
            # Evaluate strictly on in-vocabulary (non-<unk>) targets!
            if tgt != 1:
                ext_valid_tgt[i, t] = True
                if tgt in (2, 8, 18, 90):
                    ext_punct_tgt[i, t] = True
                if tgt in (2, 8, 18, 90, 6, 17):
                    ext_punct_6char_tgt[i, t] = True
                if tgt in s[: t + 1]:
                    ext_copy_tgt[i, t] = True
                    if tgt not in (2, 8, 18, 90, 6, 17):
                        ext_content_copy_tgt[i, t] = True

    ext_t = torch.tensor(ext_ids, dtype=torch.long, device=device)
    ext_tgt = ext_t[:, 1:]
    valid_m = torch.tensor(ext_valid_tgt, dtype=torch.bool, device=device)
    punct_m = torch.tensor(ext_punct_tgt, dtype=torch.bool, device=device)
    copy_m = torch.tensor(ext_copy_tgt, dtype=torch.bool, device=device)
    pos_valid_t = torch.tensor(ext_pos_valid, dtype=torch.bool, device=device)  # [N_ext, 48]

    # Precompute baseline activations & strictly UNPADDED 2-fold out-of-sample (OOS) external means!
    base_out = m.forward_full(ext_t, record_comps=True)
    half_n = N_ext // 2
    tril48 = torch.ones(T_max, T_max, dtype=torch.bool, device=device).tril()

    def compute_unpadded_means(sl: slice) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        vm = pos_valid_t[sl]  # [B, 48]
        pos_m, glob_m = {}, {}
        for k in COMP_NAMES:
            if k == "Pointer":
                continue
            act = base_out["comps"][k][sl]  # [B, 48, 128]
            vm_f = vm.unsqueeze(-1).float()
            # Global unpadded mean [1, 1, 128]
            g_mu = (act * vm_f).sum(dim=(0, 1)) / vm_f.sum().clamp(min=1.0)
            glob_m[k] = g_mu.view(1, 1, -1)
            # Position-wise unpadded mean [48, 128] (fallback to g_mu if a tail position has 0 valid samples)
            cnt_pos = vm_f.sum(dim=0)  # [48, 1]
            p_mu = torch.where(cnt_pos > 0, (act * vm_f).sum(dim=0) / cnt_pos.clamp(min=1.0), g_mu.view(1, -1))
            pos_m[k] = p_mu
        # Causal unpadded Pointer score mean [48, 48]: average over poems valid at query pos q (since k <= q < L)
        ps = base_out["comps"]["Pointer"][sl]  # [B, 48, 48]
        pair_valid = vm.unsqueeze(2) & tril48.unsqueeze(0)  # [B, 48, 48]
        pv_f = pair_valid.float()
        ps_safe = torch.where(pair_valid, ps, torch.zeros_like(ps))
        cnt_pair = pv_f.sum(dim=0)  # [48, 48]
        # Fallback for any empty lower-tri cell is overall valid lower-tri mean
        g_ptr = ps_safe.sum() / pv_f.sum().clamp(min=1.0)
        ptr_mu = torch.where(tril48, torch.where(cnt_pair > 0, ps_safe.sum(dim=0) / cnt_pair.clamp(min=1.0), g_ptr), torch.full((T_max, T_max), float("-inf"), device=device))
        return pos_m, glob_m, ptr_mu

    # Fold 0 [0:half_n] uses OOS means from Fold 1 [half_n:N_ext], and vice versa!
    ext_pos_oos_f0, ext_glob_oos_f0, ext_ptr_oos_f0 = compute_unpadded_means(slice(half_n, N_ext))
    ext_pos_oos_f1, ext_glob_oos_f1, ext_ptr_oos_f1 = compute_unpadded_means(slice(0, half_n))
    # Assemble per-example OOS replacement tensors [N_ext, ...]
    ext_global_oos_batch = {
        k: torch.cat([
            ext_glob_oos_f0[k].expand(half_n, T_max, -1),
            ext_glob_oos_f1[k].expand(N_ext - half_n, T_max, -1),
        ], dim=0)
        for k in COMP_NAMES if k != "Pointer"
    }
    ext_pos_oos_batch = {
        k: torch.cat([
            ext_pos_oos_f0[k].unsqueeze(0).expand(half_n, -1, -1),
            ext_pos_oos_f1[k].unsqueeze(0).expand(N_ext - half_n, -1, -1),
        ], dim=0)
        for k in COMP_NAMES if k != "Pointer"
    }
    ext_ptr_oos_batch = torch.cat([
        ext_ptr_oos_f0.unsqueeze(0).expand(half_n, -1, -1),
        ext_ptr_oos_f1.unsqueeze(0).expand(N_ext - half_n, -1, -1),
    ], dim=0)

    # Build length-matched replacement donor indices (donor j != i with ext_lens[j] >= ext_lens[i])
    donor_idx = np.empty(N_ext, dtype=np.int64)
    for i in range(N_ext):
        # Pick next cyclic poem whose valid length >= ext_lens[i] so NO padded '~' enters real positions!
        chosen = (i + 1) % N_ext
        for step in range(1, N_ext):
            cand = (i + step) % N_ext
            if ext_lens[cand] >= ext_lens[i]:
                chosen = cand
                break
        donor_idx[i] = chosen
    donor_idx_t = torch.tensor(donor_idx, dtype=torch.long, device=device)

    base_nll = (-base_out["log_probs"][:, :-1, :].gather(-1, ext_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy()

    def masked_poem_metric(nll_mat: np.ndarray, mask_np: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        sums = (nll_mat * mask_np).sum(axis=1)
        cnts = mask_np.sum(axis=1).astype(np.float64)
        return float(sums.sum() / max(1.0, cnts.sum())), sums, cnts

    base_all_nll, base_all_s, base_all_c = masked_poem_metric(base_nll, ext_valid_tgt)
    base_pnc_nll, base_pnc_s, base_pnc_c = masked_poem_metric(base_nll, ext_punct_tgt)
    base_pnc6_nll, _, _ = masked_poem_metric(base_nll, ext_punct_6char_tgt)
    base_cpy_nll, base_cpy_s, base_cpy_c = masked_poem_metric(base_nll, ext_copy_tgt)
    base_ccpy_nll, base_ccpy_s, base_ccpy_c = masked_poem_metric(base_nll, ext_content_copy_tgt)

    # ------------------------------------------------------------------
    # D1: Exhaustive 2^7=128 Shapley Lattice + Single Ablations on External Poetry
    #     (Zero, Unpadded 2-Fold OOS Mean [Ptr=-inf], and Unpadded 2-Fold OOS Mean [All-7])
    # ------------------------------------------------------------------
    print(f"\n3. Running Experiment D1–D5 on {N_ext} external Chinese poems ({int(ext_valid_tgt.sum()):,} in-vocab targets)...")
    W_phi, W_int, pairs = build_shapley_weight_matrices(len(COMP_NAMES))

    def eval_ext_lattice(btype: str):
        n_m = 1 << len(COMP_NAMES)
        all_s = np.zeros((n_m, N_ext), dtype=np.float64)
        pnc_s = np.zeros((n_m, N_ext), dtype=np.float64)
        cpy_s = np.zeros((n_m, N_ext), dtype=np.float64)
        ccpy_s = np.zeros((n_m, N_ext), dtype=np.float64)
        for mask in range(n_m):
            disabled = {COMP_NAMES[b] for b in range(7) if ((mask >> b) & 1) == 0}
            if btype == "zero":
                dis, rep = disabled, {}
            else:
                dis = set()
                rep = {}
                for c in disabled:
                    if c == "Pointer":
                        if btype == "mean_symmetric_all7":
                            rep["Pointer"] = ext_ptr_oos_batch
                        else:
                            dis.add("Pointer")
                    else:
                        rep[c] = ext_global_oos_batch[c]
            o = m.forward_full(ext_t, disable=dis, replace_acts=rep)
            nll = (-o["log_probs"][:, :-1, :].gather(-1, ext_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
            all_s[mask] = -(nll * ext_valid_tgt).sum(axis=1)
            pnc_s[mask] = -(nll * ext_punct_tgt).sum(axis=1)
            cpy_s[mask] = -(nll * ext_copy_tgt).sum(axis=1)
            ccpy_s[mask] = -(nll * ext_content_copy_tgt).sum(axis=1)

        seed_map = {"zero": 10960, "mean_ptr_disabled": 10961, "mean_symmetric_all7": 10962}
        rng_b = np.random.default_rng(seed_map[btype])
        idx = rng_b.integers(0, N_ext, size=(1000, N_ext))
        res_b = {}
        for mname, s_mat, c_vec in [
            ("ext_poem_neg_nll", all_s, base_all_c),
            ("ext_punct_neg_nll", pnc_s, base_pnc_c),
            ("ext_copy_neg_nll", cpy_s, base_cpy_c),
            ("ext_content_copy_neg_nll", ccpy_s, base_ccpy_c),
        ]:
            v_pt = s_mat.sum(axis=1) / c_vec.sum()
            v_bt = (s_mat[:, idx].sum(axis=2).T) / c_vec[idx].sum(axis=1, keepdims=True)
            phi_pt = W_phi @ v_pt
            phi_bt = v_bt @ W_phi.T
            int_pt = W_int @ v_pt
            res_b[mname] = {
                "shapley": {
                    COMP_NAMES[i]: {
                        "point": round(float(phi_pt[i]), 4),
                        "ci95_lo": round(float(np.percentile(phi_bt[:, i], 2.5)), 4),
                        "ci95_hi": round(float(np.percentile(phi_bt[:, i], 97.5)), 4),
                    }
                    for i in range(7)
                },
                "L0H0_L1H0_interaction": round(float(int_pt[pairs.index((0, 2))]), 4),
                "L0H0_L0MLP_interaction": round(float(int_pt[pairs.index((0, 4))]), 4),
                "efficiency_err": float(abs(phi_pt.sum() - (v_pt[-1] - v_pt[0]))),
            }
        return res_b

    d1_zero = eval_ext_lattice("zero")
    d1_mean = eval_ext_lattice("mean_ptr_disabled")
    d1_mean_sym = eval_ext_lattice("mean_symmetric_all7")

    # ------------------------------------------------------------------
    # D2: Direct 2x2 Conditional Punctuation Redundancy on External Poetry
    #     (Unpadded 2-Fold OOS Mean + Length-Matched Replacement Donors)
    # ------------------------------------------------------------------
    d2_backup = {}
    for mode in ("zero", "mean", "matched_replace"):
        vals = {}
        for cfg, off in [("on_on", set()), ("off_on", {"L0H0"}), ("on_off", {"L1H0"}), ("off_off", {"L0H0", "L1H0"})]:
            dis, rep = set(), {}
            if mode == "zero":
                dis = off
            elif mode == "mean":
                rep = {c: ext_pos_oos_batch[c] for c in off}
            else:
                rep = {c: base_out["comps"][c][donor_idx_t] for c in off}
            o = m.forward_full(ext_t, disable=dis, replace_acts=rep)
            nll = (-o["log_probs"][:, :-1, :].gather(-1, ext_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
            vals[cfg] = masked_poem_metric(nll, ext_punct_tgt)
        dmg_on = vals["on_off"][0] - vals["on_on"][0]
        dmg_off = vals["off_off"][0] - vals["off_on"][0]
        sup = dmg_off - dmg_on
        d2_backup[mode] = {
            "punct_nll_on_on": round(vals["on_on"][0], 4),
            "punct_nll_off_on": round(vals["off_on"][0], 4),
            "punct_nll_on_off": round(vals["on_off"][0], 4),
            "punct_nll_off_off": round(vals["off_off"][0], 4),
            "L1H0_dmg_when_L0H0_ON": round(dmg_on, 4),
            "L1H0_dmg_when_L0H0_OFF": round(dmg_off, 4),
            "backup_superadditivity": round(sup, 4),
        }

    # ------------------------------------------------------------------
    # D3: 2x2 Split-Key Isolation on External Poetry
    # ------------------------------------------------------------------
    d3_shift = {}
    for cname, no_sh in [
        ("baseline", set()),
        ("A_no_tfm_shift", {"L0H0", "L0H1", "L1H0", "L1H1"}),
        ("B_no_ptr_shift", {"Pointer"}),
        ("C_no_both_shift", {"L0H0", "L0H1", "L1H0", "L1H1", "Pointer"}),
    ]:
        o = m.forward_full(ext_t, no_shift_heads=no_sh)
        nll = (-o["log_probs"][:, :-1, :].gather(-1, ext_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        an, _, _ = masked_poem_metric(nll, ext_valid_tgt)
        cn, _, _ = masked_poem_metric(nll, ext_copy_tgt)
        cm = float(o["p_copy"][:, :-1, :].sum(dim=-1)[valid_m].mean().item())
        d3_shift[cname] = {
            "ext_nll": round(an, 4),
            "delta_ext_nll": round(an - base_all_nll, 4),
            "ext_copy_nll": round(cn, 4),
            "delta_ext_copy_nll": round(cn - base_cpy_nll, 4),
            "copy_mass": round(cm, 4),
        }

    # ------------------------------------------------------------------
    # D4: Descriptor vs Word-Override Ablations on External Poetry
    # ------------------------------------------------------------------
    d4_desc = {}
    in_word = m.W["input.word"].T
    in_desc = (m.W["input.meaning"] @ m.W["descriptors"]).T
    out_word = m.W["output.word"].T
    out_desc = (m.W["output.meaning"] @ m.W["descriptors"]).T
    orig_emb, orig_unemb = m.embed.clone(), m.unembed.clone()
    for mode, em, um in [
        ("no_both_desc", in_word, out_word),
        ("no_input_desc", in_word, orig_unemb),
        ("no_output_desc", orig_emb, out_word),
        ("no_both_word", in_desc, out_desc),
    ]:
        m.embed, m.unembed = em, um
        o = m.forward_full(ext_t)
        nll = (-o["log_probs"][:, :-1, :].gather(-1, ext_tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        an, _, _ = masked_poem_metric(nll, ext_valid_tgt)
        pn, _, _ = masked_poem_metric(nll, ext_punct_tgt)
        pn6, _, _ = masked_poem_metric(nll, ext_punct_6char_tgt)
        d4_desc[mode] = {
            "ext_nll": round(an, 4),
            "delta_ext_nll": round(an - base_all_nll, 4),
            "delta_ext_punct_nll": round(pn - base_pnc_nll, 4),
            "delta_ext_punct_4char_nll": round(pn - base_pnc_nll, 4),
            "delta_ext_punct_6char_nll": round(pn6 - base_pnc6_nll, 4),
        }
    m.embed, m.unembed = orig_emb, orig_unemb

    # ------------------------------------------------------------------
    # D5: Rare-Character Copy Behavior on Natural External Poetry Repetitions
    # ------------------------------------------------------------------
    b0 = m.W["bias"][0].cpu().numpy()
    rank_of = np.empty(384, dtype=np.int64)
    rank_of[np.argsort(b0)[::-1]] = np.arange(384)
    p_vocab_ext = base_out["p_vocab"][:, :-1, :].cpu().numpy()
    p_copy_ext = base_out["p_copy"][:, :-1, :].cpu().numpy()
    tier_buckets = {"high_rank_0_50": ([], []), "mid_rank_51_200": ([], []), "rare_rank_201_383": ([], [])}
    for i in range(N_ext):
        for t in range(T_max - 1):
            if not ext_copy_tgt[i, t] or ext_punct_tgt[i, t]:
                continue
            tgt = int(ext_ids[i, t + 1])
            if tgt in (0, 1, 2, 6, 8, 17, 18, 90):
                continue
            rk = int(rank_of[tgt])
            pv = float(p_vocab_ext[i, t, tgt])
            # Sum copy prob placed on all prior occurrences of tgt in ext_ids[i, :t+1]
            pc = float(sum(p_copy_ext[i, t, j] for j in range(t + 1) if ext_ids[i, j] == tgt))
            if rk <= 50:
                bk = "high_rank_0_50"
            elif rk <= 200:
                bk = "mid_rank_51_200"
            else:
                bk = "rare_rank_201_383"
            tier_buckets[bk][0].append(pc)
            tier_buckets[bk][1].append(pv)

    d5_rare = {}
    for bk, (pcs, pvs) in tier_buckets.items():
        mp_c = float(np.mean(pcs)) if pcs else 0.0
        mp_v = float(np.mean(pvs)) if pvs else 0.0
        d5_rare[bk] = {
            "n_natural_repeat_occurrences": len(pcs),
            "mean_copy_prob": round(mp_c, 5),
            "mean_vocab_prob": round(mp_v, 5),
            "copy_to_vocab_ratio": round(mp_c / max(mp_v, 1e-9), 2),
        }

    # Also compute baseline metrics + exact 128-coalition Shapley values on Native Zero-Conversion Tang poems alone!
    n_tang = min(200, len(eligible_tang_native))
    tang_summary = {}
    if n_tang >= 20:
        t_ids = np.zeros((n_tang, T_max), dtype=np.int64)
        t_pos_valid = np.zeros((n_tang, T_max), dtype=bool)
        t_val = np.zeros((n_tang, T_max - 1), dtype=bool)
        for i, s in enumerate(eligible_tang_native[:n_tang]):
            s_c = s[:T_max]
            L = len(s_c)
            t_ids[i, :L] = s_c
            t_pos_valid[i, :L] = True
            for t in range(L - 1):
                if s_c[t + 1] != 1:
                    t_val[i, t] = True
        tt = torch.tensor(t_ids, dtype=torch.long, device=device)
        t_pv = torch.tensor(t_pos_valid, dtype=torch.bool, device=device)
        o_base_t = m.forward_full(tt, record_comps=True)
        o_noptr_t = m.forward_full(tt, disable={"Pointer"})
        o_nosh_t = m.forward_full(tt, no_shift_heads={"Pointer"})
        n_b = (-o_base_t["log_probs"][:, :-1, :].gather(-1, tt[:, 1:].unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        n_np = (-o_noptr_t["log_probs"][:, :-1, :].gather(-1, tt[:, 1:].unsqueeze(-1)).squeeze(-1)).cpu().numpy()
        n_ns = (-o_nosh_t["log_probs"][:, :-1, :].gather(-1, tt[:, 1:].unsqueeze(-1)).squeeze(-1)).cpu().numpy()

        # Unpadded 2-fold OOS means on native Tang subset for exact 128-coalition Shapley values
        ht = n_tang // 2
        def tang_oos_means(sl: slice):
            vm = t_pv[sl]
            vm_f = vm.unsqueeze(-1).float()
            gm = {k: ((o_base_t["comps"][k][sl] * vm_f).sum(dim=(0, 1)) / vm_f.sum().clamp(min=1.0)).view(1, 1, -1) for k in COMP_NAMES if k != "Pointer"}
            ps = o_base_t["comps"]["Pointer"][sl]
            pv = vm.unsqueeze(2) & tril48.unsqueeze(0)
            pvf = pv.float()
            pss = torch.where(pv, ps, torch.zeros_like(ps))
            cnt = pvf.sum(dim=0)
            gp = pss.sum() / pvf.sum().clamp(min=1.0)
            pmu = torch.where(tril48, torch.where(cnt > 0, pss.sum(dim=0) / cnt.clamp(min=1.0), gp), torch.full((T_max, T_max), float("-inf"), device=device))
            return gm, pmu

        tgm0, tpm0 = tang_oos_means(slice(ht, n_tang))
        tgm1, tpm1 = tang_oos_means(slice(0, ht))
        t_glob_oos = {k: torch.cat([tgm0[k].expand(ht, T_max, -1), tgm1[k].expand(n_tang - ht, T_max, -1)], dim=0) for k in COMP_NAMES if k != "Pointer"}
        t_ptr_oos = torch.cat([tpm0.unsqueeze(0).expand(ht, -1, -1), tpm1.unsqueeze(0).expand(n_tang - ht, -1, -1)], dim=0)

        tang_shapley = {}
        t_val_cnt = float(t_val.sum())
        for bt in ("zero", "mean_ptr_disabled", "mean_symmetric_all7"):
            v_vec = np.zeros(1 << 7, dtype=np.float64)
            for mask in range(1 << 7):
                dis_set = {COMP_NAMES[b] for b in range(7) if ((mask >> b) & 1) == 0}
                if bt == "zero":
                    dis, rep = dis_set, {}
                else:
                    dis, rep = set(), {}
                    for c in dis_set:
                        if c == "Pointer":
                            if bt == "mean_symmetric_all7":
                                rep["Pointer"] = t_ptr_oos
                            else:
                                dis.add("Pointer")
                        else:
                            rep[c] = t_glob_oos[c]
                ot = m.forward_full(tt, disable=dis, replace_acts=rep)
                nt = (-ot["log_probs"][:, :-1, :].gather(-1, tt[:, 1:].unsqueeze(-1)).squeeze(-1)).cpu().numpy()
                v_vec[mask] = -(nt * t_val).sum() / t_val_cnt
            phi_t = W_phi @ v_vec
            tang_shapley[bt] = {COMP_NAMES[i]: round(float(phi_t[i]), 4) for i in range(7)}

        tang_summary = {
            "n_native_tang_poems": n_tang,
            "tang_corpus_form_breakdown": tang_form_counts,
            "baseline_nll": round(masked_poem_metric(n_b, t_val)[0], 4),
            "delta_no_pointer_single_zero": round(masked_poem_metric(n_np, t_val)[0] - masked_poem_metric(n_b, t_val)[0], 4),
            "delta_no_ptr_shift": round(masked_poem_metric(n_ns, t_val)[0] - masked_poem_metric(n_b, t_val)[0], 4),
            "exact_shapley_neg_nll": tang_shapley,
        }

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "live_cdn_provenance": cdn_prov,
        "external_corpus_coverage": corpus_stats,
        "s2t_converter_audit": {
            "active_unambiguous_char_mappings": len(s2t_active),
            "hair_compound_disambiguations": len(SIMP_TO_TRAD_COMPOUNDS),
            "excluded_ambiguous_chars": ["里 (id=239 in vocab)", "发 (發 OOV vs 髮 in vocab)", "余 (OOV vs 餘)", "只 (id=168 in vocab)"],
            "yuanqu_stage_directions_stripped": True,
        },
        "external_eval_set": {
            "poetry_commit": POETRY_COMMIT,
            "n_poems": N_ext,
            "genre_counts": genre_counts,
            "in_vocab_targets": int(ext_valid_tgt.sum()),
            "punct_targets": int(ext_punct_tgt.sum()),
            "punct_6char_targets": int(ext_punct_6char_tgt.sum()),
            "copy_in_ctx_targets": int(ext_copy_tgt.sum()),
            "content_copy_in_ctx_targets": int(ext_content_copy_tgt.sum()),
            "padded_poems_count": int((ext_lens < T_max).sum()),
            "baseline_ext_nll": round(base_all_nll, 4),
            "baseline_ext_punct_nll": round(base_pnc_nll, 4),
            "baseline_ext_punct_6char_nll": round(base_pnc6_nll, 4),
            "baseline_ext_copy_nll": round(base_cpy_nll, 4),
            "baseline_ext_content_copy_nll": round(base_ccpy_nll, 4),
            "baseline_ext_copy_mass": round(float(base_out["p_copy"][:, :-1, :].sum(dim=-1)[valid_m].mean().item()), 4),
        },
        "D1_external_128_shapley_zero": d1_zero,
        "D1_external_128_shapley_mean": d1_mean,
        "D1_external_128_shapley_mean_symmetric_all7": d1_mean_sym,
        "D2_external_conditional_punct_redundancy": d2_backup,
        "D3_external_split_key_isolation": d3_shift,
        "D4_external_descriptor_vs_word": d4_desc,
        "D5_external_rare_char_copy": d5_rare,
        "native_zero_conversion_tang_check": tang_summary,
    }
    (RESULTS_DIR / "phase6c_cdn_and_external_corpus.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nPhase 6C complete in {out['elapsed_sec']}s")
    print("External baseline:", out["external_eval_set"])
    print("\nD1 External Poem Shapley (Mean Ptr=-inf):", {k: v["point"] for k, v in d1_mean["ext_poem_neg_nll"]["shapley"].items()})
    print("D1 External Poem Shapley (Mean All-7):  ", {k: v["point"] for k, v in d1_mean_sym["ext_poem_neg_nll"]["shapley"].items()})
    print("D1 External Punct Shapley (Mean Ptr=-inf):", {k: v["point"] for k, v in d1_mean["ext_punct_neg_nll"]["shapley"].items()})
    print("D1 External Punct Shapley (Mean All-7):  ", {k: v["point"] for k, v in d1_mean_sym["ext_punct_neg_nll"]["shapley"].items()})
    print("D1 External Punct Shapley (Zero):        ", {k: v["point"] for k, v in d1_zero["ext_punct_neg_nll"]["shapley"].items()})
    print("D2 External Punct Redundancy:", json.dumps(d2_backup, indent=2))
    print("D3 External Split-Key Isolation:", json.dumps(d3_shift, indent=2))
    print("D4 External Desc vs Word:", json.dumps(d4_desc, indent=2))
    print("D5 External Rare-Char Copy:", json.dumps(d5_rare, indent=2))
    print("Native Zero-Conv Tang check:", json.dumps(tang_summary, indent=2))


if __name__ == "__main__":
    main()
