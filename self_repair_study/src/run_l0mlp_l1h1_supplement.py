#!/usr/bin/env python3
"""Quick Experiment C & D supplement for L0MLP -> L1H1 (the standout Zero-ablation-specific repair pair)."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

STUDY_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = STUDY_ROOT / "results"
sys.path.insert(0, str(STUDY_ROOT / "src"))
from run_self_repair_study import (
    SelfRepairDaughter, build_datasets, compute_masked_pos_mean,
    doc_ratio_bootstrap, make_length_matched_derangements, TOKEN_SUBSETS
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = SelfRepairDaughter(device, dtype=torch.float32)
datasets = build_datasets(m, device)

out = {}
u, d = "L0MLP", "L1H1"
alphas = [0.0, 0.25, 0.50, 0.75, 1.0]

with torch.no_grad():
    for ds_name in ("generated", "external"):
        ds = datasets[ds_name]
        ids, ref_ids, masks = ds["eval_ids"], ds["ref_ids"], ds["masks"]
        N, T = ids.shape
        tgt = ids[:, 1:]
        U_tgt = m.unembed[tgt]
        clean_out = m.forward_trace(ids, record=True)
        ref_out = m.forward_trace(ref_ids, record=True)
        clean_acts, clean_rms = clean_out["acts"], clean_out["rms"]
        clean_inv_rms = 1.0 / clean_rms["final"][:, :-1, :]
        clean_nll = (-clean_out["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)
        pos_mean_u = compute_masked_pos_mean(ref_out["acts"][u], ds.get("ref_lens")).expand(N, -1, -1)
        perm_t = torch.tensor(make_length_matched_derangements(N, [30101], ds.get("eval_lens"))[0], dtype=torch.long, device=device)

        def get_nll(o):
            return (-o["log_probs"][:, :-1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)).cpu().numpy().astype(np.float64)

        ds_res = {"dataset_fingerprint": ds.get("dataset_fingerprint"), "exp_C": {}, "exp_D": {}}
        for mode in ("zero", "pos_mean", "matched_replace"):
            u_abl = torch.zeros_like(clean_acts[u]) if mode == "zero" else (pos_mean_u if mode == "pos_mean" else clean_acts[u][perm_t])

            o_free = m.forward_trace(ids, replace_acts={u: u_abl}, record=True)
            o_fcl = m.forward_trace(ids, replace_acts={u: u_abl, d: clean_acts[d]}, record=False)
            o_frms = m.forward_trace(ids, replace_acts={u: u_abl}, frozen_rms={"final": clean_rms["final"]}, record=True)
            o_frms_cl = m.forward_trace(ids, replace_acts={u: u_abl, d: clean_acts[d]}, frozen_rms={"final": clean_rms["final"]}, record=False)
            o_arms = m.forward_trace(ids, replace_acts={u: u_abl}, frozen_rms=clean_rms, record=True)
            o_arms_cl = m.forward_trace(ids, replace_acts={u: u_abl, d: clean_acts[d]}, frozen_rms=clean_rms, record=False)

            nf, nfcl = get_nll(o_free), get_nll(o_fcl)
            nfr, nfrcl = get_nll(o_frms), get_nll(o_frms_cl)
            nar, narcl = get_nll(o_arms), get_nll(o_arms_cl)

            inv_c = clean_inv_rms.squeeze(-1)
            inv_a = (1.0 / o_free["rms"]["final"][:, :-1, :]).squeeze(-1)
            dc, da = clean_acts[d][:, :-1, :], o_free["acts"][d][:, :-1, :]
            dd = da - dc
            term_comp = (inv_c * (dd * U_tgt).sum(dim=-1)).cpu().numpy().astype(np.float64)
            term_rms = ((inv_a - inv_c) * (dc * U_tgt).sum(dim=-1)).cpu().numpy().astype(np.float64)
            term_cross = ((inv_a - inv_c) * (dd * U_tgt).sum(dim=-1)).cpu().numpy().astype(np.float64)
            term_arms = (inv_c * ((o_arms["acts"][d][:, :-1, :] - dc) * U_tgt).sum(dim=-1)).cpu().numpy().astype(np.float64)

            c_sub = {}
            for sname in TOKEN_SUBSETS:
                msk = masks[sname]
                cnt = msk.sum(axis=1).astype(np.float64)
                c_sub[sname] = {
                    "free_u_abl_delta_nll": doc_ratio_bootstrap(((nf - clean_nll) * msk).sum(axis=1), cnt, seed=30701),
                    "free_clamp_extra_nll": doc_ratio_bootstrap(((nfcl - nf) * msk).sum(axis=1), cnt, seed=30702),
                    "final_rms_frozen_clamp_extra_nll": doc_ratio_bootstrap(((nfrcl - nfr) * msk).sum(axis=1), cnt, seed=30703),
                    "all_rms_frozen_clamp_extra_nll": doc_ratio_bootstrap(((narcl - nar) * msk).sum(axis=1), cnt, seed=30704),
                    "logit_decomp_active_comp": doc_ratio_bootstrap((term_comp * msk).sum(axis=1), cnt, seed=30705),
                    "logit_decomp_passive_final_rms": doc_ratio_bootstrap((term_rms * msk).sum(axis=1), cnt, seed=30706),
                    "logit_decomp_cross_term": doc_ratio_bootstrap((term_cross * msk).sum(axis=1), cnt, seed=30707),
                    "logit_decomp_all_rms_frozen_comp": doc_ratio_bootstrap((term_arms * msk).sum(axis=1), cnt, seed=30708),
                }
            ds_res["exp_C"][mode] = c_sub

            curve = []
            for a in alphas:
                ui = (1.0 - a) * clean_acts[u] + a * u_abl
                oa = m.forward_trace(ids, replace_acts={u: ui}, record=True)
                oacl = m.forward_trace(ids, replace_acts={u: ui, d: clean_acts[d]}, record=False)
                oaf = m.forward_trace(ids, replace_acts={u: ui}, frozen_rms={"final": clean_rms["final"]}, record=False)
                oafcl = m.forward_trace(ids, replace_acts={u: ui, d: clean_acts[d]}, frozen_rms={"final": clean_rms["final"]}, record=False)
                na, nacl = get_nll(oa), get_nll(oacl)
                naf, nafcl = get_nll(oaf), get_nll(oafcl)
                dl_raw = (((oa["acts"][d][:, :-1, :] - dc) * U_tgt).sum(dim=-1) * inv_c).cpu().numpy().astype(np.float64)
                st = {"alpha": a}
                for sname in ("all", "punct"):
                    msk = masks[sname]
                    cnt = msk.sum(axis=1).astype(np.float64)
                    st[sname] = {
                        "u_delta_nll": doc_ratio_bootstrap(((na - clean_nll) * msk).sum(axis=1), cnt, seed=30711),
                        "clamp_extra_nll": doc_ratio_bootstrap(((nacl - na) * msk).sum(axis=1), cnt, seed=30712),
                        "clamp_extra_nll_final_rms_frozen": doc_ratio_bootstrap(((nafcl - naf) * msk).sum(axis=1), cnt, seed=30713),
                        "direct_logit_raw": doc_ratio_bootstrap((dl_raw * msk).sum(axis=1), cnt, seed=30714),
                    }
                curve.append(st)
            ds_res["exp_D"][mode] = curve
        out[ds_name] = ds_res

(RES_DIR / "l0mlp_l1h1_supplement.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for ds_name in ("generated", "external"):
    print(f"=== {ds_name.upper()} L0MLP->L1H1 ===")
    for mode in ("zero", "pos_mean", "matched_replace"):
        c = out[ds_name]["exp_C"][mode]["punct"]
        print(f"  {mode:15s} [punct]: free={c['free_clamp_extra_nll']['mean']:+.4f} fRMS={c['final_rms_frozen_clamp_extra_nll']['mean']:+.4f} aRMS={c['all_rms_frozen_clamp_extra_nll']['mean']:+.4f} | act={c['logit_decomp_active_comp']['mean']:+.4f} rms={c['logit_decomp_passive_final_rms']['mean']:+.4f} allRMS_comp={c['logit_decomp_all_rms_frozen_comp']['mean']:+.4f}")
        pts = [(r["alpha"], round(r["punct"]["clamp_extra_nll"]["mean"], 4)) for r in out[ds_name]["exp_D"][mode]]
        print(f"    curve: {pts}")
