#!/usr/bin/env python3
"""Track C: Inherited vs. Acquired Knowledge in Daughter.

Compares frozen descriptors against learned projections and per-character word
overrides via RSA, variance/norm scaling by frequency, alignment vs. contradiction,
twin-separation analysis, zero-overlap acquired associations, frozen positional
priors vs. realized attention, bias priors vs. learned output preferences,
frequency-stratified ablations, and descriptor-vs-word conflict interventions.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy import stats

ANALYSIS_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoint"
RES_DIR = ANALYSIS_DIR / "provenance_archaeology" / "results"

sys.path.insert(0, str(ANALYSIS_DIR / "src"))
from daughter import Daughter, rms_norm  # noqa: E402


def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    """X: [N, D] -> [N, N] cosine similarity matrix."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-12)
    return Xn @ Xn.T


def upper_tri(M: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(M.shape[0], k=1)
    return M[iu]


@torch.no_grad()
def main():
    weights = load_file(str(CHECKPOINT_DIR / "model.safetensors"))
    cfg = json.load(open(CHECKPOINT_DIR / "config.json", encoding="utf-8"))
    vocab = cfg["vocab"]
    prov = json.load(open(RES_DIR / "track_a_provenance.json", encoding="utf-8"))
    atlas = json.load(open(RES_DIR / "track_b_descriptor_atlas.json", encoding="utf-8"))
    counts = np.array(prov["reconstructed_counts_smoothed"], dtype=np.float64)
    log_counts = np.log(counts)
    B = np.load(RES_DIR / "descriptors_B_binary_96x384.npy")
    R = np.load(RES_DIR / "descriptors_R_phonology_32x384.npy")

    D = weights["descriptors"].numpy().astype(np.float64)            # (128, 384)
    W_in_w = weights["input.word"].numpy().astype(np.float64).T      # (384, 128)
    W_in_m = (weights["input.meaning"].numpy().astype(np.float64) @ D).T  # (384, 128)
    E_tot = W_in_w + W_in_m

    W_out_w = weights["output.word"].numpy().astype(np.float64).T    # (384, 128)
    W_out_m = (weights["output.meaning"].numpy().astype(np.float64) @ D).T  # (384, 128)
    U_tot = W_out_w + W_out_m

    # 1. Representational Similarity Analysis (RSA) across all 73,536 character pairs
    print("[Track C] Computing 73,536-pair RSA across fixed, projected, word, and total spaces...")
    spaces = {
        "D_full": D.T,
        "D_sem_0_95": D[:96].T,
        "D_phon_96_126": D[96:127].T,
        "E_meaning": W_in_m,
        "E_word": W_in_w,
        "E_total": E_tot,
        "U_meaning": W_out_m,
        "U_word": W_out_w,
        "U_total": U_tot,
    }
    sim_mats = {k: cosine_sim_matrix(v) for k, v in spaces.items()}
    sim_vecs = {k: upper_tri(v) for k, v in sim_mats.items()}
    names = list(spaces.keys())
    rsa_spearman = {}
    for a in names:
        rsa_spearman[a] = {}
        for b in names:
            if a == b:
                rsa_spearman[a][b] = 1.0
            else:
                r, _ = stats.spearmanr(sim_vecs[a], sim_vecs[b])
                rsa_spearman[a][b] = round(float(r), 4)

    # Also compute RSA restricted to 376 Han characters (excluding the 8 non-Han tokens)
    han_idx = [i for i in range(384) if R[31, i] < 0.5]
    rsa_han = {}
    for a in ["D_sem_0_95", "D_phon_96_126", "E_meaning", "E_word", "E_total", "U_meaning", "U_word", "U_total"]:
        rsa_han[a] = {}
        va = upper_tri(sim_mats[a][np.ix_(han_idx, han_idx)])
        for b in ["D_sem_0_95", "D_phon_96_126", "E_meaning", "E_word", "E_total", "U_meaning", "U_word", "U_total"]:
            vb = upper_tri(sim_mats[b][np.ix_(han_idx, han_idx)])
            r, _ = stats.spearmanr(va, vb)
            rsa_han[a][b] = round(float(r), 4)

    # 2. Variance/Norm budget and alignment/contradiction vs. corpus frequency
    print("[Track C] Analyzing norm budgets, word-vs-meaning alignment, and frequency scaling...")
    in_m_norm = np.linalg.norm(W_in_m, axis=1)
    in_w_norm = np.linalg.norm(W_in_w, axis=1)
    out_m_norm = np.linalg.norm(W_out_m, axis=1)
    out_w_norm = np.linalg.norm(W_out_w, axis=1)
    in_cos = np.sum(W_in_m * W_in_w, axis=1) / np.maximum(in_m_norm * in_w_norm, 1e-12)
    out_cos = np.sum(W_out_m * W_out_w, axis=1) / np.maximum(out_m_norm * out_w_norm, 1e-12)
    in_out_word_cos = np.sum(W_in_w * W_out_w, axis=1) / np.maximum(in_w_norm * out_w_norm, 1e-12)
    in_out_meaning_cos = np.sum(W_in_m * W_out_m, axis=1) / np.maximum(in_m_norm * out_m_norm, 1e-12)

    rho_in_w_freq, p_in_w_freq = stats.spearmanr(log_counts, in_w_norm)
    rho_out_w_freq, p_out_w_freq = stats.spearmanr(log_counts, out_w_norm)
    rho_in_m_freq, p_in_m_freq = stats.spearmanr(log_counts, in_m_norm)
    rho_out_m_freq, p_out_m_freq = stats.spearmanr(log_counts, out_m_norm)
    rho_in_ratio_freq, p_in_ratio_freq = stats.spearmanr(log_counts, in_w_norm / np.maximum(in_m_norm, 1e-12))
    rho_out_ratio_freq, p_out_ratio_freq = stats.spearmanr(log_counts, out_w_norm / np.maximum(out_m_norm, 1e-12))

    # Most reinforcing and most contradicting (word vs meaning) characters
    top_in_reinforce = [
        {"char": vocab[i], "id": int(i), "count": int(counts[i]), "cos": round(float(in_cos[i]), 4),
         "word_norm": round(float(in_w_norm[i]), 4), "meaning_norm": round(float(in_m_norm[i]), 4)}
        for i in np.argsort(-in_cos)[:15]
    ]
    top_in_contradict = [
        {"char": vocab[i], "id": int(i), "count": int(counts[i]), "cos": round(float(in_cos[i]), 4),
         "word_norm": round(float(in_w_norm[i]), 4), "meaning_norm": round(float(in_m_norm[i]), 4)}
        for i in np.argsort(in_cos)[:15]
    ]
    top_out_contradict = [
        {"char": vocab[i], "id": int(i), "count": int(counts[i]), "cos": round(float(out_cos[i]), 4),
         "word_norm": round(float(out_w_norm[i]), 4), "meaning_norm": round(float(out_m_norm[i]), 4)}
        for i in np.argsort(out_cos)[:15]
    ]
    top_word_override_ratio = [
        {"char": vocab[i], "id": int(i), "count": int(counts[i]),
         "in_ratio": round(float(in_w_norm[i] / max(in_m_norm[i], 1e-12)), 3),
         "out_ratio": round(float(out_w_norm[i] / max(out_m_norm[i], 1e-12)), 3),
         "in_w_norm": round(float(in_w_norm[i]), 4), "out_w_norm": round(float(out_w_norm[i]), 4)}
        for i in np.argsort(-(in_w_norm / np.maximum(in_m_norm, 1e-12)))[:20]
    ]

    # 3. Twin-separation analysis: How does training separate identical-descriptor characters?
    print("[Track C] Analyzing twin separation (full 128-d twins and 40 semantic twin groups)...")
    twin_reports = []
    for grp in atlas["ontology_structure"]["semantic_twins"]:
        ids = grp["ids"]
        pair_stats = []
        for a_i in range(len(ids)):
            for b_i in range(a_i + 1, len(ids)):
                i, j = ids[a_i], ids[b_i]
                pair_stats.append({
                    "pair": f"{vocab[i]}-{vocab[j]}",
                    "counts": [int(counts[i]), int(counts[j])],
                    "D_full_cos": round(float(sim_mats["D_full"][i, j]), 4),
                    "E_meaning_cos": round(float(sim_mats["E_meaning"][i, j]), 4),
                    "E_word_cos": round(float(sim_mats["E_word"][i, j]), 4),
                    "E_total_cos": round(float(sim_mats["E_total"][i, j]), 4),
                    "U_word_cos": round(float(sim_mats["U_word"][i, j]), 4),
                    "U_total_cos": round(float(sim_mats["U_total"][i, j]), 4),
                })
        twin_reports.append({
            "chars": grp["chars"],
            "shared_dims": grp["shared_dims"],
            "mean_E_word_cos": round(float(np.mean([p["E_word_cos"] for p in pair_stats])), 4),
            "mean_U_word_cos": round(float(np.mean([p["U_word_cos"] for p in pair_stats])), 4),
            "mean_E_total_cos": round(float(np.mean([p["E_total_cos"] for p in pair_stats])), 4),
            "mean_U_total_cos": round(float(np.mean([p["U_total_cos"] for p in pair_stats])), 4),
            "pairs": pair_stats[:10],
        })

    # Compare all semantic-twin pairs vs all non-twin pairs in E_word and U_word,
    # explicitly stratifying Han (38 groups, 90 pairs) vs non-Han (2 groups, 11 pairs),
    # and using a vertex-level permutation test (10,000 node permutations) to respect graph dependence!
    non_han_set = {0, 1, 2, 6, 8, 17, 18, 90}
    twin_pair_ew, twin_pair_uw, non_twin_ew, non_twin_uw = [], [], [], []
    han_twin_ew, han_twin_uw, han_nontwin_ew, han_nontwin_uw = [], [], [], []
    nonhan_twin_ew, nonhan_twin_uw = [], []
    han_group_means_ew, han_group_means_uw = [], []
    nonhan_group_means_ew, nonhan_group_means_uw = [], []
    same_sem_mask = (B.T @ B) > 0
    exact_sem_twin_mask = np.zeros((384, 384), dtype=bool)
    for grp, trep in zip(atlas["ontology_structure"]["semantic_twins"], twin_reports):
        is_nh_grp = any(i in non_han_set for i in grp["ids"])
        if is_nh_grp:
            nonhan_group_means_ew.append(trep["mean_E_word_cos"])
            nonhan_group_means_uw.append(trep["mean_U_word_cos"])
        else:
            han_group_means_ew.append(trep["mean_E_word_cos"])
            han_group_means_uw.append(trep["mean_U_word_cos"])
        for i in grp["ids"]:
            for j in grp["ids"]:
                if i != j:
                    exact_sem_twin_mask[i, j] = True
    for i in range(384):
        for j in range(i + 1, 384):
            both_han = (i not in non_han_set) and (j not in non_han_set)
            if exact_sem_twin_mask[i, j]:
                twin_pair_ew.append(sim_mats["E_word"][i, j])
                twin_pair_uw.append(sim_mats["U_word"][i, j])
                if both_han:
                    han_twin_ew.append(sim_mats["E_word"][i, j])
                    han_twin_uw.append(sim_mats["U_word"][i, j])
                else:
                    nonhan_twin_ew.append(sim_mats["E_word"][i, j])
                    nonhan_twin_uw.append(sim_mats["U_word"][i, j])
            else:
                non_twin_ew.append(sim_mats["E_word"][i, j])
                non_twin_uw.append(sim_mats["U_word"][i, j])
                if both_han:
                    han_nontwin_ew.append(sim_mats["E_word"][i, j])
                    han_nontwin_uw.append(sim_mats["U_word"][i, j])
    u_stat_ew, p_ew = stats.mannwhitneyu(twin_pair_ew, non_twin_ew)
    u_stat_uw, p_uw = stats.mannwhitneyu(twin_pair_uw, non_twin_uw)

    # Vertex-level permutation test (Mantel-style, 10,000 permutations of node labels)
    def vertex_perm_test(S_mat: np.ndarray, twin_mask: np.ndarray, idx_subset: np.ndarray, n_perm: int = 10000, seed: int = 42) -> dict:
        S_sub = S_mat[np.ix_(idx_subset, idx_subset)]
        M_sub = twin_mask[np.ix_(idx_subset, idx_subset)]
        iu = np.triu_indices(len(idx_subset), k=1)
        m_tri = M_sub[iu]
        n_tw = int(m_tri.sum())
        n_nt = int((~m_tri).sum())
        obs_tw = float(S_sub[iu][m_tri].mean())
        obs_nt = float(S_sub[iu][~m_tri].mean())
        obs_diff = obs_tw - obs_nt
        # Extract upper-triangle edge list of twin pairs (faster than full matrix indexing!)
        ei, ej = np.where(np.triu(M_sub, k=1))
        total_sum = float(S_sub[iu].sum())
        rng_p = np.random.default_rng(seed)
        n_ge_abs = 0
        n_le_obs = 0
        for _ in range(n_perm):
            perm = rng_p.permutation(len(idx_subset))
            tw_sum = float(S_sub[perm[ei], perm[ej]].sum())
            nt_sum = total_sum - tw_sum
            d = (tw_sum / n_tw) - (nt_sum / n_nt)
            if abs(d) >= abs(obs_diff):
                n_ge_abs += 1
            if d <= obs_diff:
                n_le_obs += 1
        return {
            "n_vertices": len(idx_subset),
            "n_twin_pairs": n_tw,
            "twin_mean": round(obs_tw, 4),
            "nontwin_mean": round(obs_nt, 4),
            "diff_twin_minus_nontwin": round(obs_diff, 4),
            "vertex_perm_two_sided_p": round((n_ge_abs + 1) / (n_perm + 1), 5),
            "vertex_perm_one_sided_less_p": round((n_le_obs + 1) / (n_perm + 1), 5),
            "n_perms": n_perm,
        }

    all_idx_arr = np.arange(384, dtype=np.int64)
    han_idx_arr = np.array([i for i in range(384) if i not in non_han_set], dtype=np.int64)
    vperm_all_ew = vertex_perm_test(sim_mats["E_word"], exact_sem_twin_mask, all_idx_arr, n_perm=10000, seed=42)
    vperm_all_uw = vertex_perm_test(sim_mats["U_word"], exact_sem_twin_mask, all_idx_arr, n_perm=10000, seed=43)
    vperm_han_ew = vertex_perm_test(sim_mats["E_word"], exact_sem_twin_mask, han_idx_arr, n_perm=10000, seed=44)
    vperm_han_uw = vertex_perm_test(sim_mats["U_word"], exact_sem_twin_mask, han_idx_arr, n_perm=10000, seed=45)

    # 4. Relationships ABSENT from descriptors (zero shared semantic tags B[:,i]·B[:,j] == 0)
    # yet strongly aligned in learned E_word or U_word!
    zero_overlap_ew = []
    zero_overlap_uw = []
    for i in han_idx:
        for j in han_idx:
            if j <= i:
                continue
            if not same_sem_mask[i, j]:
                zero_overlap_ew.append((float(sim_mats["E_word"][i, j]), i, j))
                zero_overlap_uw.append((float(sim_mats["U_word"][i, j]), i, j))
    zero_overlap_ew.sort(reverse=True)
    zero_overlap_uw.sort(reverse=True)
    top_acquired_no_desc_in = [
        {"pair": f"{vocab[i]}-{vocab[j]}", "counts": [int(counts[i]), int(counts[j])],
         "E_word_cos": round(val, 4), "U_word_cos": round(float(sim_mats["U_word"][i, j]), 4),
         "D_full_cos": round(float(sim_mats["D_full"][i, j]), 4)}
        for val, i, j in zero_overlap_ew[:25]
    ]
    top_acquired_no_desc_out = [
        {"pair": f"{vocab[i]}-{vocab[j]}", "counts": [int(counts[i]), int(counts[j])],
         "U_word_cos": round(val, 4), "E_word_cos": round(float(sim_mats["E_word"][i, j]), 4),
         "D_full_cos": round(float(sim_mats["D_full"][i, j]), 4)}
        for val, i, j in zero_overlap_uw[:25]
    ]

    # 5. Positional priors vs. realized attention behavior & Bias priors vs. learned output preferences
    print("[Track C] Measuring positional priors vs realized attention and bias vs marginal output...")
    model = Daughter.load(str(CHECKPOINT_DIR), dtype=torch.float64)
    poems = json.load(open(ANALYSIS_DIR / "results" / "heldout_poems_1000.json", encoding="utf-8"))
    gen_batch = torch.tensor([s[:48] for s in poems[:200]], dtype=torch.long)
    inp = gen_batch[:, :-1]  # [200, 47]
    tgt = gen_batch[:, 1:]   # [200, 47]
    T = inp.shape[1]

    cache = {}
    lp = model.forward(inp, cache=cache)  # [200, 47, 384]
    probs = lp.exp()

    # Positional prior vs realized attention per head (and Pointer)
    pos_vs_attn = {}
    head_pos_map = [
        ("layers.0.heads.0", "position.0"),
        ("layers.0.heads.1", "position.1"),
        ("layers.1.heads.0", "position.0"),
        ("layers.1.heads.1", "position.1"),
    ]
    for hname, pname in head_pos_map:
        A_real = cache[hname].numpy()  # [200, 47, 47]
        P_mat = model.W[pname][:T, :T].clone()
        P_mat = P_mat.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), -torch.inf)
        A_prior = P_mat.softmax(-1).numpy()  # [47, 47]
        # Compute per-position (t >= 10 for meaningful context) KL(A_real || A_prior), d=0,1,2,3.. mass
        kls = []
        d_real = np.zeros(16)
        d_prior = np.zeros(16)
        mean_dist_real, mean_dist_prior = [], []
        n_pos = 0
        for t in range(15, T):
            pr = A_prior[t, : t + 1]
            re = A_real[:, t, : t + 1]  # [200, t+1]
            # KL per sequence
            kl_t = np.sum(re * (np.log(np.maximum(re, 1e-15)) - np.log(np.maximum(pr[None, :], 1e-15))), axis=-1)
            kls.append(float(kl_t.mean()))
            dists = np.arange(t, -1, -1)
            mean_dist_prior.append(float(np.sum(pr * dists)))
            mean_dist_real.append(float(np.mean(np.sum(re * dists[None, :], axis=-1))))
            for d in range(16):
                d_prior[d] += pr[t - d]
                d_real[d] += re[:, t - d].mean()
            n_pos += 1
        d_prior /= n_pos
        d_real /= n_pos
        pos_vs_attn[hname] = {
            "position_buffer": pname,
            "mean_kl_real_vs_prior_nats": round(float(np.mean(kls)), 4),
            "prior_mean_distance": round(float(np.mean(mean_dist_prior)), 3),
            "realized_mean_distance": round(float(np.mean(mean_dist_real)), 3),
            "prior_d0_d1_d2_d3": [round(float(x), 4) for x in d_prior[:4]],
            "realized_d0_d1_d2_d3": [round(float(x), 4) for x in d_real[:4]],
            "realized_total_variation_from_prior": round(float(0.5 * np.sum(np.abs(d_real - d_prior))), 4),
        }

    # Pointer realized copy weight vs prior
    copy_w = cache["copy"].numpy()  # [200, 47, 47]
    pos_vs_attn["pointer_copy"] = {
        "position_buffer": "position.2",
        "mean_total_copy_mass_t15_46": round(float(copy_w[:, 15:, :].sum(axis=-1).mean()), 4),
        "mean_max_single_copy_weight_t15_46": round(float(copy_w[:, 15:, :].max(axis=-1).mean()), 4),
    }

    # Bias prior vs empirical marginal output probability across 200 generated poems
    p_bias = F.softmax(model.W["bias"][0], dim=-1).numpy()
    p_model_marg = probs.mean(dim=(0, 1)).numpy()
    kl_marg_bias = float(np.sum(p_model_marg * np.log(np.maximum(p_model_marg, 1e-15) / np.maximum(p_bias, 1e-15))))
    rho_bias_marg, _ = stats.spearmanr(p_bias, p_model_marg)
    log_ratio_marg_bias = np.log(np.maximum(p_model_marg, 1e-15) / np.maximum(p_bias, 1e-15))
    top_boosted = [
        {"char": vocab[i], "id": int(i), "count": int(counts[i]),
         "p_bias": round(float(p_bias[i]), 6), "p_model": round(float(p_model_marg[i]), 6),
         "log_ratio": round(float(log_ratio_marg_bias[i]), 3)}
        for i in np.argsort(-log_ratio_marg_bias)[:15]
    ]
    top_suppressed = [
        {"char": vocab[i], "id": int(i), "count": int(counts[i]),
         "p_bias": round(float(p_bias[i]), 6), "p_model": round(float(p_model_marg[i]), 6),
         "log_ratio": round(float(log_ratio_marg_bias[i]), 3)}
        for i in np.argsort(log_ratio_marg_bias)[:15]
    ]

    # 6. Frequency-stratified dependence on frozen descriptors vs learned word overrides
    print("[Track C] Running frequency-stratified ablation (descriptors vs word overrides)...")
    saved_embed = model.embed.clone()
    saved_unembed = model.unembed.clone()
    nll_intact = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()

    model.embed = model.W["input.word"].T.clone()
    model.unembed = model.W["output.word"].T.clone()
    nll_no_desc = -model.forward(inp).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()

    model.embed = (model.W["input.meaning"] @ model.W["descriptors"]).T
    model.unembed = (model.W["output.meaning"] @ model.W["descriptors"]).T
    nll_no_word = -model.forward(inp).gather(-1, tgt.unsqueeze(-1)).squeeze(-1).numpy()

    model.embed = saved_embed
    model.unembed = saved_unembed

    tgt_np = tgt.numpy()
    tgt_counts = counts[tgt_np]
    punct_set = {model.id[c] for c in ["。", "，", "？", "！", "\n", " ", "~"]}
    is_han_tgt = np.vectorize(lambda x: x not in punct_set and x != 1)(tgt_np)
    # Frequency strata on Han targets
    bins = [(1, 20, "rare_1_20"), (21, 50, "low_21_50"), (51, 150, "mid_51_150"), (151, 500, "high_151_500"), (501, 10000, "very_high_501+")]
    freq_strata = []
    for lo, hi, label in bins:
        m = is_han_tgt & (tgt_counts >= lo) & (tgt_counts <= hi)
        if m.sum() == 0:
            continue
        d_desc = float((nll_no_desc[m] - nll_intact[m]).mean())
        d_word = float((nll_no_word[m] - nll_intact[m]).mean())
        freq_strata.append({
            "stratum": label,
            "n_targets": int(m.sum()),
            "intact_nll": round(float(nll_intact[m].mean()), 4),
            "delta_nll_no_desc": round(d_desc, 4),
            "delta_nll_no_word": round(d_word, 4),
            "desc_to_word_damage_ratio": round(d_desc / max(d_word, 1e-6), 3),
        })
    # Also add non-Han / structural stratum
    m_struct = (~is_han_tgt) & (tgt_np != 1)
    freq_strata.append({
        "stratum": "structural_punct_nonhan",
        "n_targets": int(m_struct.sum()),
        "intact_nll": round(float(nll_intact[m_struct].mean()), 4),
        "delta_nll_no_desc": round(float((nll_no_desc[m_struct] - nll_intact[m_struct]).mean()), 4),
        "delta_nll_no_word": round(float((nll_no_word[m_struct] - nll_intact[m_struct]).mean()), 4),
        "desc_to_word_damage_ratio": round(
            float((nll_no_desc[m_struct] - nll_intact[m_struct]).mean())
            / max(float((nll_no_word[m_struct] - nll_intact[m_struct]).mean()), 1e-6),
            3,
        ),
    })

    # 7. Counterfactual Conflict Resolution: Swap descriptor vs swap word override at the cue token!
    # Prompts with clear semantic/collocational cues:
    # (prompt_prefix, cue_char, donor_char, target_A (natural for cue), target_B (natural for donor))
    print("[Track C] Running counterfactual descriptor-vs-word conflict experiments...")
    conflict_cases = [
        ("~我", "愛", "聽", "你", "聲"),        # 我愛 -> 你 vs 我聽 -> 聲
        ("~我的", "名", "女", "字", "兒"),      # 我的名 -> 字 vs 我的女 -> 兒
        ("~今夜的", "月", "花", "光", "開"),    # 今夜的月 -> 光 vs 今夜的花 -> 開
        ("~我", "忘", "記", "了", "得"),        # 我忘 -> 了 vs 我記 -> 得
        ("~春", "風", "花", "吹", "開"),        # 春風 -> 吹 vs 春花 -> 開
        ("~女", "兒", "人", "。", "的"),        # 女兒 -> 。 vs 女人 -> 的
        ("~聽", "見", "你", "聲", "唱"),        # 聽見 -> 聲 vs 聽你 -> 唱
        ("~你", "。", "愛", "我", "你"),        # 你。 -> 我 vs 你愛 -> 你
        ("~我給她", "名", "花", "字", "兒"),    # 我給她名 -> 字 vs 我給她花 -> 兒
        ("~一", "年", "點", "年", "點"),        # 一年 -> 年 vs 一點 -> 點 (or 歲)
    ]
    # Run each case under 4 embedding conditions for the cue position ONLY:
    # (1) clean cue (cue_desc + cue_word)
    # (2) hybrid_donor_desc (donor_desc + cue_word) -> tests descriptor dominance!
    # (3) hybrid_donor_word (cue_desc + donor_word) -> tests learned-word dominance!
    # (4) clean donor (donor_desc + donor_word)
    W = model.W
    E_m_t = (W["input.meaning"] @ W["descriptors"]).T
    E_w_t = W["input.word"].T

    def forward_with_last_embed(prefix_ids, last_vec, last_token_id=0, use_pointer=False):
        ids_t = torch.tensor([prefix_ids + [last_token_id]], dtype=torch.long)
        x = model.embed[ids_t].clone()
        x[0, -1] = last_vec
        T_c = ids_t.shape[1]
        for l in range(model.c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(model.c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = model._scores(h, n, i).softmax(-1)
                add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
            x = x + add
            act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
            x = x + act @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        logits = x @ model.unembed.T + W["bias"][:T_c]
        if not use_pointer:
            return F.softmax(logits[0, -1], dim=-1).numpy()
        ptr = model._scores(x, "pointer", model.c["heads"])
        both = torch.cat([logits, ptr], dim=-1).softmax(dim=-1)
        p, copy = both[..., :384], both[..., 384:]
        copied = torch.zeros_like(p).scatter_add_(2, ids_t[:, None, :].expand(-1, T_c, -1), copy)
        return (p + copied)[0, -1].numpy()

    def run_conflict_suite(use_pointer: bool):
        rows, d_all, w_all, d_hi, w_hi = [], [], [], [], []
        for prefix, cue, donor, tgt_a, tgt_b in conflict_cases:
            pids = model.encode(prefix)
            ci, di, ai, bi = model.id[cue], model.id[donor], model.id[tgt_a], model.id[tgt_b]
            p_cue = forward_with_last_embed(pids, E_m_t[ci] + E_w_t[ci], last_token_id=ci, use_pointer=use_pointer)
            p_don = forward_with_last_embed(pids, E_m_t[di] + E_w_t[di], last_token_id=di, use_pointer=use_pointer)
            p_hyb_desc = forward_with_last_embed(pids, E_m_t[di] + E_w_t[ci], last_token_id=ci, use_pointer=use_pointer)
            p_hyb_word = forward_with_last_embed(pids, E_m_t[ci] + E_w_t[di], last_token_id=ci, use_pointer=use_pointer)

            def lo(p):
                return float(math.log(max(p[bi], 1e-12) / max(p[ai], 1e-12)))

            lo_cue, lo_don = lo(p_cue), lo(p_don)
            lo_hd, lo_hw = lo(p_hyb_desc), lo(p_hyb_word)
            span = lo_don - lo_cue
            frac_desc = (lo_hd - lo_cue) / span if abs(span) > 1e-4 else 0.0
            frac_word = (lo_hw - lo_cue) / span if abs(span) > 1e-4 else 0.0
            if abs(span) > 0.5:
                d_all.append(frac_desc)
                w_all.append(frac_word)
            if abs(span) >= 2.0:
                d_hi.append(frac_desc)
                w_hi.append(frac_word)
            rows.append({
                "prompt": f"{prefix}[{cue}->{donor}] ({tgt_a} vs {tgt_b})",
                "span_log_odds": round(span, 3),
                "top1_clean_cue": vocab[int(np.argmax(p_cue))],
                "top1_donor_desc_plus_cue_word": vocab[int(np.argmax(p_hyb_desc))],
                "top1_cue_desc_plus_donor_word": vocab[int(np.argmax(p_hyb_word))],
                "top1_clean_donor": vocab[int(np.argmax(p_don))],
                "log_odds_cue": round(lo_cue, 3),
                "log_odds_donor": round(lo_don, 3),
                "log_odds_swap_desc": round(lo_hd, 3),
                "log_odds_swap_word": round(lo_hw, 3),
                "desc_share_of_shift": round(frac_desc, 3),
                "word_share_of_shift": round(frac_word, 3),
            })
        return {
            "use_pointer": use_pointer,
            "mean_descriptor_share_all_span_gt05": round(float(np.mean(d_all)), 4),
            "mean_word_share_all_span_gt05": round(float(np.mean(w_all)), 4),
            "median_descriptor_share_all": round(float(np.median(d_all)), 4),
            "median_word_share_all": round(float(np.median(w_all)), 4),
            "n_high_span_ge2": len(d_hi),
            "mean_descriptor_share_high_span_ge2": round(float(np.mean(d_hi)), 4) if d_hi else None,
            "mean_word_share_high_span_ge2": round(float(np.mean(w_hi)), 4) if w_hi else None,
            "cases": rows,
        }

    conflict_ptr_on = run_conflict_suite(use_pointer=True)
    conflict_ptr_off = run_conflict_suite(use_pointer=False)
    conflict_results = conflict_ptr_on["cases"]
    desc_win_fracs = [c["desc_share_of_shift"] for c in conflict_results if abs(c["span_log_odds"]) > 0.5]
    word_win_fracs = [c["word_share_of_shift"] for c in conflict_results if abs(c["span_log_odds"]) > 0.5]

    out = {
        "rsa_all_384_spearman": rsa_spearman,
        "rsa_han_376_spearman": rsa_han,
        "norm_and_alignment_summary": {
            "mean_in_meaning_norm": round(float(in_m_norm.mean()), 4),
            "mean_in_word_norm": round(float(in_w_norm.mean()), 4),
            "mean_out_meaning_norm": round(float(out_m_norm.mean()), 4),
            "mean_out_word_norm": round(float(out_w_norm.mean()), 4),
            "in_meaning_variance_share": round(float(np.sum(in_m_norm**2) / np.sum(in_m_norm**2 + in_w_norm**2)), 4),
            "out_meaning_variance_share": round(float(np.sum(out_m_norm**2) / np.sum(out_m_norm**2 + out_w_norm**2)), 4),
            "mean_cos_in_meaning_vs_word": round(float(in_cos.mean()), 4),
            "std_cos_in_meaning_vs_word": round(float(in_cos.std()), 4),
            "mean_cos_out_meaning_vs_word": round(float(out_cos.mean()), 4),
            "std_cos_out_meaning_vs_word": round(float(out_cos.std()), 4),
            "mean_cos_in_word_vs_out_word": round(float(in_out_word_cos.mean()), 4),
            "mean_cos_in_meaning_vs_out_meaning": round(float(in_out_meaning_cos.mean()), 4),
            "freq_correlations": {
                "log_count_vs_in_word_norm": {"rho": round(float(rho_in_w_freq), 4), "p": float(p_in_w_freq)},
                "log_count_vs_out_word_norm": {"rho": round(float(rho_out_w_freq), 4), "p": float(p_out_w_freq)},
                "log_count_vs_in_meaning_norm": {"rho": round(float(rho_in_m_freq), 4), "p": float(p_in_m_freq)},
                "log_count_vs_out_meaning_norm": {"rho": round(float(rho_out_m_freq), 4), "p": float(p_out_m_freq)},
                "log_count_vs_in_word_to_meaning_ratio": {"rho": round(float(rho_in_ratio_freq), 4), "p": float(p_in_ratio_freq)},
                "log_count_vs_out_word_to_meaning_ratio": {"rho": round(float(rho_out_ratio_freq), 4), "p": float(p_out_ratio_freq)},
            },
            "top_in_reinforce": top_in_reinforce,
            "top_in_contradict": top_in_contradict,
            "top_out_contradict": top_out_contradict,
            "top_word_override_ratio": top_word_override_ratio,
        },
        "twin_separation": {
            "n_exact_sem_twin_pairs": len(twin_pair_ew),
            "n_han_twin_pairs": len(han_twin_ew),
            "n_nonhan_twin_pairs": len(nonhan_twin_ew),
            "twin_mean_E_word_cos": round(float(np.mean(twin_pair_ew)), 4),
            "nontwin_mean_E_word_cos": round(float(np.mean(non_twin_ew)), 4),
            "E_word_dyadic_uncorrected_mw_p": float(p_ew),
            "twin_mean_U_word_cos": round(float(np.mean(twin_pair_uw)), 4),
            "nontwin_mean_U_word_cos": round(float(np.mean(non_twin_uw)), 4),
            "U_word_dyadic_uncorrected_mw_p": float(p_uw),
            "han_only_stratification": {
                "n_han_groups": len(han_group_means_ew),
                "han_group_unweighted_mean_E_word_cos": round(float(np.mean(han_group_means_ew)), 4),
                "han_group_frac_negative_E_word": round(float(np.mean(np.array(han_group_means_ew) < 0)), 4),
                "han_group_unweighted_mean_U_word_cos": round(float(np.mean(han_group_means_uw)), 4),
                "han_group_frac_negative_U_word": round(float(np.mean(np.array(han_group_means_uw) < 0)), 4),
                "han_pair_mean_E_word_cos": round(float(np.mean(han_twin_ew)), 4),
                "han_pair_mean_U_word_cos": round(float(np.mean(han_twin_uw)), 4),
                "nonhan_pair_mean_E_word_cos": round(float(np.mean(nonhan_twin_ew)), 4),
                "nonhan_pair_mean_U_word_cos": round(float(np.mean(nonhan_twin_uw)), 4),
            },
            "vertex_permutation_tests": {
                "all_384_E_word": vperm_all_ew,
                "all_384_U_word": vperm_all_uw,
                "han_376_E_word": vperm_han_ew,
                "han_376_U_word": vperm_han_uw,
            },
            "group_details": twin_reports,
        },
        "acquired_relationships_absent_from_descriptors": {
            "top25_E_word_zero_desc_overlap": top_acquired_no_desc_in,
            "top25_U_word_zero_desc_overlap": top_acquired_no_desc_out,
        },
        "positional_prior_vs_realized_attention": pos_vs_attn,
        "bias_prior_vs_marginal_output": {
            "kl_marginal_vs_bias_nats": round(kl_marg_bias, 4),
            "spearman_bias_vs_marginal": round(float(rho_bias_marg), 4),
            "top15_boosted_over_bias": top_boosted,
            "top15_suppressed_below_bias": top_suppressed,
        },
        "frequency_stratified_ablation": freq_strata,
        "counterfactual_conflict_resolution": {
            "pointer_on": conflict_ptr_on,
            "pointer_off_legacy": conflict_ptr_off,
            "mean_descriptor_share_of_log_odds_shift": conflict_ptr_on["mean_descriptor_share_all_span_gt05"],
            "mean_word_share_of_log_odds_shift": conflict_ptr_on["mean_word_share_all_span_gt05"],
            "cases": conflict_results,
        },
    }
    out_path = RES_DIR / "track_c_inherited_vs_acquired.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[Track C] DONE -> {out_path}")
    print("  Norm/Var summary:", {k: v for k, v in out["norm_and_alignment_summary"].items() if isinstance(v, float)})
    print("  Freq correlations:", out["norm_and_alignment_summary"]["freq_correlations"])
    print("  RSA (Han 376) D_sem vs E_word:", rsa_han["D_sem_0_95"]["E_word"], "vs E_total:", rsa_han["D_sem_0_95"]["E_total"], "vs U_word:", rsa_han["D_sem_0_95"]["U_word"], "vs U_total:", rsa_han["D_sem_0_95"]["U_total"])
    print("  Twin vertex-perm ALL-384: E_word=", vperm_all_ew, "U_word=", vperm_all_uw)
    print("  Twin vertex-perm HAN-376: E_word=", vperm_han_ew, "U_word=", vperm_han_uw)
    print("  Han group unweighted:", out["twin_separation"]["han_only_stratification"])
    print("  Frequency-stratified ablation:")
    for s in freq_strata:
        print(f"    {s['stratum']:25s} (n={s['n_targets']:4d}): intact={s['intact_nll']:.3f}, dNoDesc={s['delta_nll_no_desc']:+.3f}, dNoWord={s['delta_nll_no_word']:+.3f}, ratio={s['desc_to_word_damage_ratio']:.2f}x")
    print("  Conflict resolution (Pointer ON):", {k: v for k, v in conflict_ptr_on.items() if k != "cases"})
    print("  Conflict resolution (Pointer OFF):", {k: v for k, v in conflict_ptr_off.items() if k != "cases"})
    for c in conflict_results:
        print(f"    {c['prompt']:24s}: clean={c['top1_clean_cue']} | swapDesc={c['top1_donor_desc_plus_cue_word']} ({c['desc_share_of_shift']:+.2f}) | swapWord={c['top1_cue_desc_plus_donor_word']} ({c['word_share_of_shift']:+.2f}) | donor={c['top1_clean_donor']}")


if __name__ == "__main__":
    main()
