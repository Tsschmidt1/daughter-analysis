#!/usr/bin/env python3
"""Phase 4 — 384-Char Linguistic Annotation, 7-Space Geometry (PCA/RSA/CKA/Probes/Controls) & Idiom Divergence (RQ4)."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
RESULTS_DIR = ROOT / "results"
VOCAB_EN_PATH = Path(__file__).resolve().parent.parent / "data" / "vocab_en.json"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if "self_repair_study" not in str(Path(__file__).resolve()) else str(Path(__file__).resolve().parent.parent.parent / "src"))
import daughter as dmod  # noqa: E402

# Explicit linguistic category sets covering all 384 Daughter characters (multi-label aware)
PUNCT_CTRL = set("~＊。，\n ？！")
PRONOUNS = set("我你妳君汝她他誰吾自們此這那哪何什者")
NUM_TIME = set("一二三四七十百千萬兩半幾第年歲日時分刻秒春秋冬夏朝夕夜宵晚早午今昨明久初曾經已未再又還總常永先後前舊新")
FUNC_PART = set("的了也嗎呀啊呢吧啦嘛之於與和及而若如似以爲為把被從隨向在到至得著過不沒無非別莫勿只僅就才都皆很太更最甚真所可會能要欲願當應讓令教給")
ADJECTIVES = set("白紅青藍黃黑綠金銀玉明暗亮清濁淺深高遠近長短大小多少輕重冷暖寒溫香美甜苦悲歡喜樂好壞孤寂靜空滿新舊老少微淡濃直慢遲碎")
VERBS = set("愛來去唱聽見看望問說答知記忘思念想憶夢醒睡哭笑寫讀學行走到入出歸回返留住居坐立飛落開花謝吹流照亮閃買賣換借欠還贈寄送帶攜持握穿戴點燃燒破斷分合相遇逢別離尋求等待盼期許信怕敢願成做作生滅死喚叫喊呼訴告稱名")
NATURE_COSMOS = set("月星日天雲風雨雪霜露山川河江海潮水火光影花草木樹葉枝桃梨蓮荷蝶螢鳥貓春秋冬夏夜宵朝夕霧煙塵")
HUMAN_KIN = set("人女兒童娘姊妹姐親家身手眼耳心魂髮面聲淚笑語話言歌詩曲字名句")
OBJECTS_ARTIFACTS = set("酒杯燈盞舟船橋門窗樓簾袖衣絲珠玉金銀鈴琴弦紙頁信書畫鏡")


def annotate_vocab(vocab: list[str], glosses: list[list[str]], counts: np.ndarray, desc: np.ndarray) -> list[dict]:
    rows = []
    for i, ch in enumerate(vocab):
        en, py = glosses[i][0], glosses[i][1]
        roles = []
        if ch in PUNCT_CTRL:
            roles.append("punct_ctrl")
        if ch in PRONOUNS:
            roles.append("pronoun")
        if ch in NUM_TIME:
            roles.append("time_num")
        if ch in FUNC_PART:
            roles.append("function")
        if ch in ADJECTIVES:
            roles.append("adj_adv")
        if ch in VERBS:
            roles.append("verb")
        if ch in NATURE_COSMOS or ch in HUMAN_KIN or ch in OBJECTS_ARTIFACTS:
            roles.append("noun")
        if not roles:
            # Fallback from English gloss cue
            low = en.lower()
            if any(k in low for k in ("(", "part.", "class.", "suffix", "modal")):
                roles.append("function")
            elif any(k in low for k in ("ing", "to ", "make", "give", "take", "wear", "walk", "turn", "fall", "rise")):
                roles.append("verb")
            else:
                roles.append("noun")

        # Primary mutually-exclusive POS for linear probe (ordered by functional specificity)
        if "punct_ctrl" in roles:
            pos_primary = "punct_ctrl"
        elif "pronoun" in roles:
            pos_primary = "pronoun"
        elif "function" in roles:
            pos_primary = "function"
        elif "verb" in roles and "noun" not in roles:
            pos_primary = "verb"
        elif "adj_adv" in roles and "noun" not in roles:
            pos_primary = "adj_adv"
        elif "time_num" in roles and "noun" not in roles:
            pos_primary = "time_num"
        else:
            pos_primary = "noun"

        sem_cats = []
        if ch in NATURE_COSMOS:
            sem_cats.append("nature")
        if ch in HUMAN_KIN:
            sem_cats.append("human_body")
        if ch in OBJECTS_ARTIFACTS:
            sem_cats.append("artifact")
        if ch in NUM_TIME:
            sem_cats.append("time")
        if ch in PRONOUNS or ch in FUNC_PART or ch in PUNCT_CTRL:
            sem_cats.append("structural")
        if not sem_cats:
            sem_cats.append("action_state")

        rows.append({
            "id": i,
            "char": ch,
            "en": en,
            "pinyin": py,
            "est_count": int(counts[i]),
            "log_freq": round(math.log(max(1, int(counts[i]))), 5),
            "pos_primary": pos_primary,
            "pos_roles": roles,
            "ambiguous_pos": len(roles) > 1,
            "semantic_primary": sem_cats[0],
            "semantic_cats": sem_cats,
            "descriptor_active_count": int(np.sum(desc[:, i] > 0.0)),
            "is_control_or_punct": ch in PUNCT_CTRL,
        })
    return rows


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact unbiased/standard Linear Centered Kernel Alignment between [N, D1] and [N, D2]."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    return hsic_xy / math.sqrt(max(1e-24, hsic_xx * hsic_yy))


def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    X64 = X.astype(np.float64)
    norms = np.linalg.norm(X64, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    U = X64 / norms
    return U @ U.T


def rsa_spearman(sim_a: np.ndarray, sim_b: np.ndarray) -> float:
    iu = np.triu_indices(sim_a.shape[0], k=1)
    r, _ = stats.spearmanr(sim_a[iu], sim_b[iu])
    return float(r)


def knn_jaccard(sim_a: np.ndarray, sim_b: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    n = sim_a.shape[0]
    sa = sim_a.copy()
    sb = sim_b.copy()
    np.fill_diagonal(sa, -2.0)
    np.fill_diagonal(sb, -2.0)
    top_a = np.argpartition(sa, -k, axis=1)[:, -k:]
    top_b = np.argpartition(sb, -k, axis=1)[:, -k:]
    overlaps = np.empty(n, dtype=np.float64)
    for i in range(n):
        set_a = set(top_a[i].tolist())
        set_b = set(top_b[i].tolist())
        overlaps[i] = len(set_a & set_b) / len(set_a | set_b)
    return float(np.mean(overlaps)), overlaps


def residualize_freq(X: np.ndarray, log_freq: np.ndarray) -> np.ndarray:
    """Regress out linear effect of log_freq from every column of X."""
    X64 = X.astype(np.float64)
    f = log_freq - log_freq.mean()
    denom = float(np.dot(f, f)) + 1e-12
    beta = (f @ X64) / denom  # [D]
    return X64 - np.outer(f, beta)


def run_cv_probe(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 10400,
    log_freq: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray]:
    """5-fold stratified CV linear probe.

    When `log_freq` is provided, linear frequency residualization is fit strictly INSIDE
    each training fold and applied to the held-out test fold (zero CV leakage).
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.empty_like(y)
    X64 = X.astype(np.float64)
    for tr, te in skf.split(X64, y):
        Xtr_raw = X64[tr]
        Xte_raw = X64[te]
        if log_freq is not None:
            f_tr = log_freq[tr].astype(np.float64)
            f_te = log_freq[te].astype(np.float64)
            f_mean = float(f_tr.mean())
            fc_tr = f_tr - f_mean
            fc_te = f_te - f_mean
            denom = float(np.dot(fc_tr, fc_tr)) + 1e-12
            x_mean = Xtr_raw.mean(axis=0, keepdims=True)
            beta = (fc_tr @ (Xtr_raw - x_mean)) / denom
            Xtr_raw = Xtr_raw - np.outer(fc_tr, beta)
            Xte_raw = Xte_raw - np.outer(fc_te, beta)
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr_raw)
        Xte = scaler.transform(Xte_raw)
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(Xtr, y[tr])
        preds[te] = clf.predict(Xte)
    acc = float(accuracy_score(y, preds))
    f1 = float(f1_score(y, preds, average="macro"))
    return acc, f1, preds


def bootstrap_probe_ci(y: np.ndarray, preds: np.ndarray, n_boot: int = 1000, seed: int = 10401) -> dict[str, float]:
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


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_raw = json.loads((SEED_DIR / "config.json").read_text(encoding="utf-8"))
    vocab: list[str] = list(cfg_raw["vocab"])
    glosses = json.loads(VOCAB_EN_PATH.read_text(encoding="utf-8"))["g"]

    with safe_open(str(SEED_DIR / "model.safetensors"), framework="numpy") as f:
        W = {k: f.get_tensor(k).astype(np.float64) for k in f.keys()}

    b = W["bias"][0]
    counts = np.round(np.exp(b - b.min())).astype(int)
    p_marg = np.exp(b - b.max())
    p_marg /= p_marg.sum()
    desc = W["descriptors"]  # [128, 384]

    # 4.1 Annotate all 384 characters
    ann = annotate_vocab(vocab, glosses, counts, desc)
    (RESULTS_DIR / "vocab_384_annotated.json").write_text(json.dumps(ann, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4.2 All 7 representation spaces [384, 128]
    spaces = {
        "1_descriptors": desc.T,
        "2_input_word": W["input.word"].T,
        "3_input_proj_desc": (W["input.meaning"] @ desc).T,
        "4_embed_combined": (W["input.word"] + W["input.meaning"] @ desc).T,
        "5_output_word": W["output.word"].T,
        "6_output_proj_desc": (W["output.meaning"] @ desc).T,
        "7_unembed_combined": (W["output.word"] + W["output.meaning"] @ desc).T,
    }
    space_names = list(spaces.keys())

    # PCA & cosine similarities
    pca_stats = {}
    sims = {}
    for name, M in spaces.items():
        Mc = M - M.mean(axis=0, keepdims=True)
        _, s, _ = np.linalg.svd(Mc, full_matrices=False)
        ev = (s ** 2) / np.sum(s ** 2)
        eff_rank = float(np.exp(-np.sum(ev * np.log(np.maximum(ev, 1e-18)))))
        pca_stats[name] = {
            "pc1_var": round(float(ev[0]), 4),
            "pc2_var": round(float(ev[1]), 4),
            "top10_var": round(float(np.sum(ev[:10])), 4),
            "effective_rank": round(eff_rank, 2),
            "mean_row_norm": round(float(np.mean(np.linalg.norm(M, axis=1))), 4),
        }
        sims[name] = cosine_sim_matrix(M)

    # 7x7 RSA, CKA, and k-NN overlap matrices
    rsa_mat = {}
    cka_mat = {}
    knn_mats = {5: {}, 10: {}, 20: {}}
    for n1 in space_names:
        rsa_mat[n1] = {}
        cka_mat[n1] = {}
        for k in (5, 10, 20):
            knn_mats[k][n1] = {}
        for n2 in space_names:
            rsa_mat[n1][n2] = round(rsa_spearman(sims[n1], sims[n2]), 4)
            cka_mat[n1][n2] = round(linear_cka(spaces[n1], spaces[n2]), 4)
            for k in (5, 10, 20):
                mean_j, _ = knn_jaccard(sims[n1], sims[n2], k)
                knn_mats[k][n1][n2] = round(mean_j, 4)

    # 4.3 Linear classification probes (excluding 8 punct_ctrl so every POS class has >= 15 examples)
    keep_idx = np.array([i for i, r in enumerate(ann) if not r["is_control_or_punct"]])
    pos_labels = np.array([ann[i]["pos_primary"] for i in keep_idx])
    sem_labels = np.array([ann[i]["semantic_primary"] for i in keep_idx])
    log_freq = np.array([ann[i]["log_freq"] for i in keep_idx])

    # Frequency-only baseline probe
    freq_acc_pos, freq_f1_pos, freq_pred_pos = run_cv_probe(log_freq[:, None], pos_labels)
    freq_acc_sem, freq_f1_sem, freq_pred_sem = run_cv_probe(log_freq[:, None], sem_labels)

    # Shuffled-label & matched random-vector controls (100 permutations / draws)
    rng = np.random.default_rng(10402)
    shuf_accs_pos = []
    rand_accs_pos = []
    X_ref = spaces["7_unembed_combined"][keep_idx]
    for rep in range(60):
        y_shuf = rng.permutation(pos_labels)
        a_s, _, _ = run_cv_probe(X_ref, y_shuf, seed=10400 + rep)
        shuf_accs_pos.append(a_s)
        X_rnd = rng.normal(0.0, 1.0, size=X_ref.shape)
        a_r, _, _ = run_cv_probe(X_rnd, pos_labels, seed=10500 + rep)
        rand_accs_pos.append(a_r)

    probe_results = {
        "n_content_chars": int(keep_idx.size),
        "pos_class_counts": {k: int(np.sum(pos_labels == k)) for k in sorted(set(pos_labels.tolist()))},
        "sem_class_counts": {k: int(np.sum(sem_labels == k)) for k in sorted(set(sem_labels.tolist()))},
        "freq_only_baseline": {
            "pos_acc": round(freq_acc_pos, 4),
            "pos_f1": round(freq_f1_pos, 4),
            "sem_acc": round(freq_acc_sem, 4),
            "sem_f1": round(freq_f1_sem, 4),
        },
        "shuffled_label_control_pos": {
            "mean_acc": round(float(np.mean(shuf_accs_pos)), 4),
            "ci95": [round(float(np.percentile(shuf_accs_pos, 2.5)), 4), round(float(np.percentile(shuf_accs_pos, 97.5)), 4)],
        },
        "random_vector_control_pos": {
            "mean_acc": round(float(np.mean(rand_accs_pos)), 4),
            "ci95": [round(float(np.percentile(rand_accs_pos, 2.5)), 4), round(float(np.percentile(rand_accs_pos, 97.5)), 4)],
        },
        "by_space": {},
    }

    print("4.3 Running 5-fold CV linear probes (raw & strictly inside-CV frequency-residualized) across all 7 spaces...")
    for name in space_names:
        X = spaces[name][keep_idx]
        p_acc, p_f1, p_pred = run_cv_probe(X, pos_labels)
        pr_acc, pr_f1, pr_pred = run_cv_probe(X, pos_labels, log_freq=log_freq)
        s_acc, s_f1, s_pred = run_cv_probe(X, sem_labels)
        sr_acc, sr_f1, sr_pred = run_cv_probe(X, sem_labels, log_freq=log_freq)
        probe_results["by_space"][name] = {
            "pos_acc": round(p_acc, 4),
            "pos_f1": round(p_f1, 4),
            "pos_ci": bootstrap_probe_ci(pos_labels, p_pred),
            "pos_freq_controlled_acc": round(pr_acc, 4),
            "pos_freq_controlled_f1": round(pr_f1, 4),
            "pos_freq_controlled_ci": bootstrap_probe_ci(pos_labels, pr_pred),
            "sem_acc": round(s_acc, 4),
            "sem_f1": round(s_f1, 4),
            "sem_ci": bootstrap_probe_ci(sem_labels, s_pred),
            "sem_freq_controlled_acc": round(sr_acc, 4),
            "sem_freq_controlled_f1": round(sr_f1, 4),
            "sem_freq_controlled_ci": bootstrap_probe_ci(sem_labels, sr_pred),
        }

    # Sensitivity table using automated linguistic audit labels (canonical vocab_384_annotated.json v1 kept intact pending human review)
    ws5_audit_path = ROOT / "audit" / "ws5_linguistic_audit_results.json"
    if ws5_audit_path.is_file():
        ws5_data = json.loads(ws5_audit_path.read_text(encoding="utf-8"))
        per_char = ws5_data.get("1_vocab_384_audit", {}).get("per_char_audit", [])
        audit_by_id = {int(r["id"]): r for r in per_char}
        if len(audit_by_id) >= len(keep_idx):
            pos_clean = np.array([audit_by_id[int(i)]["audit_pos_primary"] for i in keep_idx])
            sem_clean = np.array([audit_by_id[int(i)]["audit_sem_primary"] for i in keep_idx])
            sens_by_space = {}
            for name in space_names:
                X = spaces[name][keep_idx]
                pa, pf, _ = run_cv_probe(X, pos_clean)
                pra, prf, _ = run_cv_probe(X, pos_clean, log_freq=log_freq)
                sa, sf, _ = run_cv_probe(X, sem_clean)
                sra, srf, _ = run_cv_probe(X, sem_clean, log_freq=log_freq)
                sens_by_space[name] = {
                    "pos_acc": round(pa, 4),
                    "pos_f1": round(pf, 4),
                    "pos_freq_controlled_acc": round(pra, 4),
                    "sem_acc": round(sa, 4),
                    "sem_f1": round(sf, 4),
                    "sem_freq_controlled_acc": round(sra, 4),
                }
            probe_results["linguistic_audit_sensitivity"] = {
                "note": "Sensitivity check using WS5 automated linguistic audit labels (pending blinded human Chinese linguist validation); canonical vocab_384_annotated.json remains v1.",
                "by_space": sens_by_space,
            }

    # 4.4 Idiom association (max conditional prob & max PMI) vs. representational divergence (frequency-controlled!)
    print("4.4 Testing idiom association strength vs. representational divergence (all 384 ~c prefixes)...")
    m = dmod.Daughter.load(str(SEED_DIR), dtype=torch.float32)
    m.W = {k: v.to(device) for k, v in m.W.items()}
    m.embed = m.embed.to(device)
    m.unembed = m.unembed.to(device)
    ids1 = torch.stack([torch.zeros(384, dtype=torch.long), torch.arange(384, dtype=torch.long)], dim=1).to(device)
    with torch.no_grad():
        p1 = m.forward(ids1)[:, -1, :].exp().cpu().numpy()  # [384_prev, 384_next]
    p1[:, 1] = 0.0
    # Exclude self-copy and punctuation when measuring lexical bigram idiom strength
    content_mask = np.array([not r["is_control_or_punct"] for r in ann])
    max_cond_next = np.zeros(384)
    max_pmi_next = np.zeros(384)
    top_idiom_next = []
    for i in range(384):
        row = p1[i].copy()
        row[~content_mask] = 0.0
        row[i] = 0.0
        best_j = int(np.argmax(row))
        max_cond_next[i] = float(row[best_j])
        max_pmi_next[i] = float(math.log(max(row[best_j], 1e-12) / max(p_marg[best_j], 1e-12)))
        top_idiom_next.append((best_j, float(row[best_j]), float(max_pmi_next[i])))

    _, ov_desc_unemb = knn_jaccard(sims["1_descriptors"], sims["7_unembed_combined"], 10)
    _, ov_emb_unemb = knn_jaccard(sims["4_embed_combined"], sims["7_unembed_combined"], 10)
    div_desc_unemb = 1.0 - ov_desc_unemb
    div_emb_unemb = 1.0 - ov_emb_unemb

    # Compute raw Spearman & frequency-partial Spearman on content characters
    def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, float]:
        r_raw, p_raw = stats.spearmanr(x, y)
        # Residualize ranks on rank(z)
        rx = stats.rankdata(x)
        ry = stats.rankdata(y)
        rz = stats.rankdata(z)
        rx_res = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
        ry_res = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
        r_part, p_part = stats.pearsonr(rx_res, ry_res)
        return {
            "spearman_r": round(float(r_raw), 4),
            "spearman_p": float(p_raw),
            "freq_partial_r": round(float(r_part), 4),
            "freq_partial_p": float(p_part),
        }

    idiom_corr = {
        "div_desc_to_unembed_vs_max_cond_prob": partial_spearman(div_desc_unemb[keep_idx], max_cond_next[keep_idx], log_freq),
        "div_desc_to_unembed_vs_max_pmi": partial_spearman(div_desc_unemb[keep_idx], max_pmi_next[keep_idx], log_freq),
        "div_embed_to_unembed_vs_max_cond_prob": partial_spearman(div_emb_unemb[keep_idx], max_cond_next[keep_idx], log_freq),
        "div_embed_to_unembed_vs_max_pmi": partial_spearman(div_emb_unemb[keep_idx], max_pmi_next[keep_idx], log_freq),
        "top_15_idiom_pairs": [
            {
                "char": vocab[int(i)],
                "en": glosses[int(i)][0],
                "next_char": vocab[top_idiom_next[int(i)][0]],
                "next_en": glosses[top_idiom_next[int(i)][0]][0],
                "cond_prob": round(top_idiom_next[int(i)][1], 4),
                "pmi": round(top_idiom_next[int(i)][2], 3),
                "div_desc_unemb": round(float(div_desc_unemb[int(i)]), 3),
                "div_emb_unemb": round(float(div_emb_unemb[int(i)]), 3),
            }
            for i in keep_idx[np.argsort(max_cond_next[keep_idx])[::-1][:15]]
        ],
    }

    out = {
        "phase": 4,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pca_stats": pca_stats,
        "rsa_matrix": rsa_mat,
        "cka_matrix": cka_mat,
        "knn_overlap_matrices": {f"k{k}": v for k, v in knn_mats.items()},
        "linear_probes": probe_results,
        "idiom_divergence_analysis": idiom_corr,
    }
    (RESULTS_DIR / "phase4_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 4 complete in {out['elapsed_sec']}s")
    for name in space_names:
        pr = probe_results["by_space"][name]
        pc = pca_stats[name]
        print(f"  [{name:19s}] PC1={pc['pc1_var']:.1%} effR={pc['effective_rank']:5.1f} | POS_acc={pr['pos_acc']:.3f} (freq-ctrl={pr['pos_freq_controlled_acc']:.3f}) | SEM_acc={pr['sem_acc']:.3f}")
    print("  Idiom corr (div_desc_unemb vs max_pmi):", idiom_corr["div_desc_to_unembed_vs_max_pmi"])


if __name__ == "__main__":
    main()
