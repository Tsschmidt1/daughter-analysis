import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from daughter import Daughter, rms_norm

SEED_DIR = Path(__import__("os").environ.get("DAUGHTER_CHECKPOINT_DIR", str(Path(__file__).resolve().parent.parent / "checkpoint")))
OUT_DIR = Path(__file__).resolve().parent.parent / "results"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

t0 = time.time()
raw_w = load_file(str(SEED_DIR / "model.safetensors"))
cfg = json.loads((SEED_DIR / "config.json").read_text(encoding="utf8"))
vocab = cfg["vocab"]
poems_data = json.loads((OUT_DIR / "heldout_poems_1000.json").read_text(encoding="utf8"))
annot_data = json.loads((OUT_DIR / "vocab_384_annotated.json").read_text(encoding="utf8"))
gloss_map = {item["id"]: item.get("en", item["char"]) for item in annot_data}

# Poems tensor [1000, 48]
if isinstance(poems_data, dict) and "poems_ids" in poems_data:
    poem_ids_list = poems_data["poems_ids"]
elif isinstance(poems_data, dict) and "poems" in poems_data:
    p0 = poems_data["poems"][0]
    if isinstance(p0, dict) and "ids" in p0:
        poem_ids_list = [p["ids"] for p in poems_data["poems"]]
    else:
        cid = {ch: i for i, ch in enumerate(vocab)}
        poem_ids_list = [[cid.get(ch, 1) for ch in p] for p in poems_data["poems"]]
else:
    poem_ids_list = poems_data

poems = torch.tensor(poem_ids_list, dtype=torch.long, device=device)  # [N, T]
N, T = poems.shape
inputs = poems[:, :-1]   # [N, T-1]
targets = poems[:, 1:]   # [N, T-1]

punct_4_ids = {vocab.index(c) for c in ["。", "，", "？", "！"] if c in vocab}
punct_6_ids = {vocab.index(c) for c in ["。", "，", "？", "！", "\n", " "] if c in vocab}
punct_4_mask = torch.zeros_like(targets, dtype=torch.bool)
for pid in punct_4_ids:
    punct_4_mask |= (targets == pid)
punct_6_mask = torch.zeros_like(targets, dtype=torch.bool)
for pid in punct_6_ids:
    punct_6_mask |= (targets == pid)
punct_mask = punct_4_mask  # Primary harmonized 4-char prose punctuation mask matching phase5/phase6a-c

def build_model_variant(mode="baseline", dtype=torch.float32):
    W = {k: v.to(device=device, dtype=dtype).clone() for k, v in raw_w.items()}
    if mode == "no_input_desc":
        W["input.meaning"].zero_()
    elif mode == "no_output_desc":
        W["output.meaning"].zero_()
    elif mode == "no_both_desc":
        W["input.meaning"].zero_()
        W["output.meaning"].zero_()
    elif mode == "no_input_word":
        W["input.word"].zero_()
    elif mode == "no_output_word":
        W["output.word"].zero_()
    elif mode == "no_both_word":
        W["input.word"].zero_()
        W["output.word"].zero_()
    m = Daughter(W, cfg, dtype=dtype)
    return m

@torch.no_grad()
def eval_variant(mode):
    m = build_model_variant(mode, dtype=torch.float32)
    B = 200
    all_lp = []
    for s in range(0, N, B):
        lp = m.forward(inputs[s:s+B])
        all_lp.append(lp)
    lp = torch.cat(all_lp, dim=0)  # [N, T-1, 384]
    nll_tok = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [N, T-1]
    nll_poem = nll_tok.mean(dim=-1)  # [N]
    punct_4_nll = nll_tok[punct_4_mask].mean().item()
    punct_6_nll = nll_tok[punct_6_mask].mean().item()
    return lp, nll_poem, punct_4_nll, punct_6_nll

base_lp, base_nll_poem, base_punct_4_nll, base_punct_6_nll = eval_variant("baseline")
base_probs = base_lp.exp()
base_top1 = base_lp.argmax(-1)

rng = np.random.default_rng(10555)
def paired_bootstrap_ci(diff_arr, n_boot=2000):
    idx = rng.integers(0, len(diff_arr), size=(n_boot, len(diff_arr)))
    means = diff_arr[idx].mean(axis=1)
    return {
        "mean": round(float(diff_arr.mean()), 5),
        "median": round(float(np.median(diff_arr)), 5),
        "std": round(float(diff_arr.std()), 5),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 5),
    }

desc_results = {}
for mode in ["no_input_desc", "no_output_desc", "no_both_desc", "no_input_word", "no_output_word", "no_both_word"]:
    lp, nll_poem, punct_4_nll, punct_6_nll = eval_variant(mode)
    diff = (nll_poem - base_nll_poem).cpu().numpy()
    kl = (base_probs * (base_lp - lp)).sum(-1).mean().item()
    top1 = (lp.argmax(-1) == base_top1).float().mean().item()
    desc_results[mode] = {
        "poem_nll_mean": round(float(nll_poem.mean().item()), 4),
        "delta_nll": paired_bootstrap_ci(diff),
        "delta_punct_nll": round(float(punct_4_nll - base_punct_4_nll), 4),
        "delta_punct_4char_nll": round(float(punct_4_nll - base_punct_4_nll), 4),
        "delta_punct_6char_nll": round(float(punct_6_nll - base_punct_6_nll), 4),
        "kl_vs_baseline": round(float(kl), 4),
        "top1_agreement": round(float(top1), 4),
    }

# --- Figure 11: Exact token-by-token attribution trace on a rich held-out validation poem ---
m64 = build_model_variant("baseline", dtype=torch.float64)
# Choose a held-out poem with high refrain/copy diversity and interesting punctuation
best_idx = 0
best_score = -1.0
for idx in range(min(100, N)):
    ids_i = poems[idx:idx+1, :-1]
    tgt_i = poems[idx, 1:]
    cache = {}
    lp_i = m64.forward(ids_i, cache=cache)[0]
    copy_mat = cache["copy"][0]  # [T-1, T-1]
    copy_mass = copy_mat.sum(-1).mean().item()
    uniq_ratio = len(set(poems[idx].tolist())) / T
    # Prefer balanced copy mass (0.20..0.38) and good vocab variety (not degenerate loop)
    if 0.20 <= copy_mass <= 0.40 and 0.45 <= uniq_ratio <= 0.72:
        score = copy_mass * uniq_ratio
        if score > best_score:
            best_score = score
            best_idx = idx

seq_ids = poems[best_idx:best_idx+1, :-1]   # [1, 47]
tgt_ids = poems[best_idx, 1:]               # [47]
W = m64.W
c = m64.c
T_in = seq_ids.shape[1]

with torch.no_grad():
    x0 = m64.embed[seq_ids]
    h0 = rms_norm(x0)
    l0h0 = m64._scores(h0, "layers.0.heads.0", 0).softmax(-1) @ (h0 @ W["layers.0.heads.0.v"].T) @ W["layers.0.heads.0.o"].T
    l0h1 = m64._scores(h0, "layers.0.heads.1", 1).softmax(-1) @ (h0 @ W["layers.0.heads.1.v"].T) @ W["layers.0.heads.1.o"].T
    x_mid0 = x0 + l0h0 + l0h1
    l0mlp = (rms_norm(x_mid0) @ W["layers.0.first"].T).relu() @ W["layers.0.second"].T
    x1 = x_mid0 + l0mlp

    h1 = rms_norm(x1)
    l1h0 = m64._scores(h1, "layers.1.heads.0", 0).softmax(-1) @ (h1 @ W["layers.1.heads.0.v"].T) @ W["layers.1.heads.0.o"].T
    l1h1 = m64._scores(h1, "layers.1.heads.1", 1).softmax(-1) @ (h1 @ W["layers.1.heads.1.v"].T) @ W["layers.1.heads.1.o"].T
    x_mid1 = x1 + l1h0 + l1h1
    l1mlp = (rms_norm(x_mid1) @ W["layers.1.first"].T).relu() @ W["layers.1.second"].T
    x_final = x_mid1 + l1mlp

    inv_rms = 1.0 / (x_final.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
    x_norm = x_final * inv_rms
    logits_vocab = x_norm @ m64.unembed.T + W["bias"][:T_in]
    ptr_scores = m64._scores(x_norm, "pointer", c["heads"])
    both = torch.cat([logits_vocab, ptr_scores], dim=-1).softmax(-1)
    p_vocab = both[0, :, :c["vocab"]]
    p_copy_pos = both[0, :, c["vocab"]:]
    copied = torch.zeros_like(p_vocab).scatter_add_(1, seq_ids[0, None, :].expand(T_in, -1), p_copy_pos)
    p_total = p_vocab + copied

    comps = {
        "embed": x0, "L0H0": l0h0, "L0H1": l0h1, "L0MLP": l0mlp,
        "L1H0": l1h0, "L1H1": l1h1, "L1MLP": l1mlp,
    }
    trace = []
    for t in range(T_in):
        tok_in = int(seq_ids[0, t].item())
        tok_tgt = int(tgt_ids[t].item())
        u_vec = m64.unembed[tok_tgt]
        scale = float(inv_rms[0, t, 0].item())
        c_dict = {"bias": round(float(W["bias"][t, tok_tgt].item()), 4)}
        for cname, ctensor in comps.items():
            c_dict[cname] = round(float((ctensor[0, t] * scale @ u_vec).item()), 4)
        # Find best copy source position for tok_tgt
        src_positions = [i for i in range(t + 1) if int(seq_ids[0, i].item()) == tok_tgt]
        best_src_dist = None
        if src_positions:
            best_pos = max(src_positions, key=lambda i: float(p_copy_pos[t, i].item()))
            best_src_dist = t - best_pos
        trace.append({
            "pos": t,
            "input_char": vocab[tok_in],
            "target_char": vocab[tok_tgt],
            "target_en": gloss_map.get(tok_tgt, vocab[tok_tgt]),
            "p_total": round(float(p_total[t, tok_tgt].item()), 5),
            "p_vocab": round(float(p_vocab[t, tok_tgt].item()), 5),
            "p_copy_target": round(float(copied[t, tok_tgt].item()), 5),
            "total_copy_mass": round(float(p_copy_pos[t].sum().item()), 5),
            "best_src_dist": best_src_dist,
            "contrib": c_dict,
        })

out = {
    "elapsed_sec": round(time.time() - t0, 2),
    "descriptor_and_word_ablations": desc_results,
    "figure11_poem_index": best_idx,
    "figure11_poem_text": "".join(vocab[i] for i in poems[best_idx].tolist()),
    "figure11_trace": trace,
}
(OUT_DIR / "phase5_supplement.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8")
print(json.dumps(desc_results, indent=2))
print("Fig 11 poem idx:", best_idx)
print("Fig 11 text:", out["figure11_poem_text"])
print("Sample trace rows:", json.dumps(trace[:6], ensure_ascii=False))
