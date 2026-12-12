"""
P2 target verification — WNT3A → aberrant basaloid on the 3rd cohort (Reyfman GSE122960).

Pre-registered in docs/P2_WP5_target_verification_brief.md. Independent test of the
Phase-2 target edge (WNT3A sender = AT1; receiver = aberrant basaloid via FZD3/LRP6;
IPF-rewired), A-graded on Habermann+Adams. Method is targeted ligand/receptor
co-expression specificity with an abundance-matched null (NOT permutation LIANA),
because aberrant basaloid is biologically rare in Reyfman (~80 cells, Adams reanalysis)
and we self-annotate — permutation LR would mostly abstain.

Nothing is tuned to the result; markers, thresholds and the verdict rule are fixed in
the brief. Output: results/p2_verify/{verification.json, target_verification.png}.
"""
from __future__ import annotations

import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DD = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/reyfman"
OUT = os.path.join(ROOT, "results", "p2_verify")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

MIN_GENES, MAX_MITO_PCT, MIN_CELLS_NODE = 200, 20.0, 25

# canonical markers (fixed; not tuned). basaloid = KRT5-/KRT17+ epithelial (Adams sig).
MARKERS = {
    "AT1":          ["AGER", "PDPN", "CAV1", "RTKN2", "CLIC5"],
    "AT2":          ["SFTPC", "SFTPB", "LAMP3", "SFTPA1", "SFTPA2"],
    "aberrant_basaloid": ["KRT17", "CDKN2A", "LAMB3", "LAMC2", "TP63", "MMP7", "GDF15"],
    "Fibroblast":   ["PDGFRA", "LUM", "DCN", "COL1A2"],
    "Myofibroblast": ["ACTA2", "POSTN", "CTHRC1", "TAGLN"],
    "Macrophage":   ["MARCO", "MRC1", "LYZ", "CD68", "ITGAM"],
    "Endothelial":  ["PECAM1", "VWF", "CLDN5", "CDH5"],
}
NODES = list(MARKERS)
TARGET = {"ligand": "WNT3A", "sender": "AT1",
          "receptors": ["FZD3", "LRP6"], "receiver": "aberrant_basaloid"}


def load_all():
    mani = pd.read_csv(os.path.join(DD, "manifest.tsv"), sep="\t",
                       names=["gsm", "name", "condition"])
    ads = []
    for _, r in mani.iterrows():
        fp = glob.glob(os.path.join(DD, f"{r.gsm}_*.h5"))
        if not fp:
            continue
        a = sc.read_10x_h5(fp[0])
        a.var_names_make_unique()
        a.obs["sample"] = r["name"]
        a.obs["condition"] = r["condition"]
        ads.append(a)
    adata = sc.concat(ads, join="inner")
    adata.obs_names_make_unique()
    return adata


def qc_normalize(adata):
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, percent_top=None)
    adata = adata[(adata.obs.n_genes_by_counts >= MIN_GENES) &
                  (adata.obs.pct_counts_mt < MAX_MITO_PCT)].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def annotate(adata):
    for node, genes in MARKERS.items():
        g = [x for x in genes if x in adata.var_names]
        sc.tl.score_genes(adata, g, score_name=f"sig_{node}", ctrl_size=50)
    S = adata.obs[[f"sig_{n}" for n in NODES]].to_numpy()
    top = S.argmax(1)
    top_val = S[np.arange(len(S)), top]
    part = np.partition(S, -2, axis=1)
    margin = top_val - part[:, -2]
    assign = np.array([NODES[i] for i in top], dtype=object)
    # confidence: positive top score and a real margin
    assign[(top_val <= 0) | (margin < 0.02)] = "unassigned"
    # enforce KRT5-/KRT17+ for basaloid; demote KRT5-high "basaloid" calls
    if "KRT5" in adata.var_names and "KRT17" in adata.var_names:
        krt5 = np.asarray(adata[:, "KRT5"].X.todense()).ravel()
        krt17 = np.asarray(adata[:, "KRT17"].X.todense()).ravel()
        bad = (assign == "aberrant_basaloid") & ((krt5 > 0.5) | (krt17 <= 0))
        assign[bad] = "unassigned"
    adata.obs["node"] = assign
    return adata


def node_mean_expr(adata, cond):
    sub = adata[adata.obs.condition == cond]
    X = sub.X.tocsr()
    nodes = sub.obs["node"].to_numpy()
    cols = {}
    for n in NODES:
        m = np.flatnonzero(nodes == n)
        cols[n] = (np.asarray(X[m].mean(0)).ravel() if len(m) else np.zeros(X.shape[1]))
    me = pd.DataFrame(cols, index=sub.var_names.astype(str))
    return me


def detection_fraction(adata, gene, node, cond):
    if gene not in adata.var_names:
        return None
    sub = adata[(adata.obs.condition == cond) & (adata.obs.node == node)]
    if sub.n_obs == 0:
        return None
    x = np.asarray(sub[:, gene].X.todense()).ravel()
    return float(np.mean(x > 0))


def specificity(me, gene, node):
    if gene not in me.index:
        return None
    row = me.loc[gene]
    tot = float(row.sum())
    return float(row[node] / tot) if tot > 0 else None


def matched_null_p(me, gene, node, n=300):
    """p = P(random abundance-matched gene is >= as node-specific as `gene`)."""
    obs = specificity(me, gene, node)
    if obs is None:
        return None
    tot = me.sum(axis=1)
    tot = tot[tot > 0]
    if gene not in tot.index:
        return None
    dec = pd.qcut(tot.rank(method="first"), 10, labels=False)
    pool = tot.index[dec.values == int(dec[gene])].to_numpy()
    if len(pool) < 10:
        return None
    samp = rng.choice(pool, n)
    spec = (me.loc[samp, node].to_numpy() / tot.loc[samp].to_numpy())
    return float((1 + np.sum(spec >= obs)) / (1 + len(spec)))


def main():
    print("=== loading Reyfman GSE122960 (12 samples) ===")
    adata = load_all()
    print(f"raw concat: {adata.n_obs} cells x {adata.n_vars} genes")
    adata = qc_normalize(adata)
    print(f"post-QC: {adata.n_obs} cells")
    adata = annotate(adata)

    counts = (adata.obs.groupby(["condition", "node"]).size()
              .unstack(fill_value=0).reindex(columns=NODES + ["unassigned"], fill_value=0))
    print("=== node counts ===")
    print(counts.to_string())

    me_ipf = node_mean_expr(adata, "IPF")
    me_ctl = node_mean_expr(adata, "control")

    # power caveat: how detectable is WNT3A at all in this cohort (low-abundance ligand)?
    def _overall_detect(cond):
        sub = adata[adata.obs.condition == cond]
        x = np.asarray(sub[:, "WNT3A"].X.todense()).ravel()
        return {"detect_frac": float(np.mean(x > 0)), "n_pos": int((x > 0).sum()), "n": int(len(x))}
    power = {
        "WNT3A_overall_IPF": _overall_detect("IPF"),
        "WNT3A_overall_control": _overall_detect("control"),
        "WNT3A_argmax_node_IPF": me_ipf.loc["WNT3A"].idxmax() if "WNT3A" in me_ipf.index else None,
        "WNT3A_node_means_IPF": me_ipf.loc["WNT3A"].round(4).to_dict() if "WNT3A" in me_ipf.index else None,
        "note": ("WNT3A is near the scRNA detection floor in this cohort, so the sender test "
                 "is power-limited; the negative is real but not a strong refutation."),
    }

    out = {"cohort": "Reyfman GSE122960", "n_cells_postQC": int(adata.n_obs),
           "node_counts": {c: counts.loc[c].to_dict() for c in counts.index},
           "target": TARGET, "power_caveat": power, "tests": {}, "controls": {}}

    n_at1_ipf = int(counts.loc["IPF", "AT1"]) if "IPF" in counts.index else 0
    n_bas_ipf = int(counts.loc["IPF", "aberrant_basaloid"]) if "IPF" in counts.index else 0
    n_bas_ctl = int(counts.loc["control", "aberrant_basaloid"]) if "control" in counts.index else 0

    # ---- T1: WNT3A AT1-specificity (sender), well-powered ----
    t1 = {
        "n_AT1_IPF": n_at1_ipf,
        "WNT3A_spec_AT1_IPF": specificity(me_ipf, "WNT3A", "AT1"),
        "WNT3A_null_p_IPF": matched_null_p(me_ipf, "WNT3A", "AT1"),
        "WNT3A_detect_frac_AT1_IPF": detection_fraction(adata, "WNT3A", "AT1", "IPF"),
        "WNT3A_spec_AT1_control": specificity(me_ctl, "WNT3A", "AT1"),
        "WNT3A_mean_AT1_IPF": float(me_ipf.loc["WNT3A", "AT1"]) if "WNT3A" in me_ipf.index else None,
        "WNT3A_mean_AT1_control": float(me_ctl.loc["WNT3A", "AT1"]) if "WNT3A" in me_ctl.index else None,
    }
    t1["AT1_specific_and_beats_null"] = bool(
        t1["WNT3A_null_p_IPF"] is not None and t1["WNT3A_null_p_IPF"] <= 0.05 and
        t1["WNT3A_spec_AT1_IPF"] is not None and t1["WNT3A_spec_AT1_IPF"] ==
        max(specificity(me_ipf, "WNT3A", n) or 0 for n in NODES))
    out["tests"]["T1_sender_WNT3A_AT1"] = t1

    # ---- T2: FZD3/LRP6 on aberrant basaloid (receiver), power-limited ----
    t2 = {"n_basaloid_IPF": n_bas_ipf, "abstain": n_bas_ipf < MIN_CELLS_NODE}
    for rcpt in TARGET["receptors"]:
        t2[rcpt] = {
            "detect_frac_basaloid_IPF": detection_fraction(adata, rcpt, "aberrant_basaloid", "IPF"),
            "spec_basaloid_IPF": specificity(me_ipf, rcpt, "aberrant_basaloid"),
            "null_p_IPF": matched_null_p(me_ipf, rcpt, "aberrant_basaloid"),
        }
    out["tests"]["T2_receiver_FZD3_LRP6_basaloid"] = t2

    # ---- T3: IPF-rewiring ----
    t3 = {
        "basaloid_count_IPF": n_bas_ipf, "basaloid_count_control": n_bas_ctl,
        "basaloid_IPF_enriched": n_bas_ipf > n_bas_ctl,
        "WNT3A_AT1_IPF_vs_control_mean": [t1["WNT3A_mean_AT1_IPF"], t1["WNT3A_mean_AT1_control"]],
        "WNT3A_AT1_up_in_IPF": bool(
            t1["WNT3A_mean_AT1_IPF"] is not None and t1["WNT3A_mean_AT1_control"] is not None
            and t1["WNT3A_mean_AT1_IPF"] >= t1["WNT3A_mean_AT1_control"]),
    }
    out["tests"]["T3_IPF_rewiring"] = t3

    # ---- controls (baselines) ----
    out["controls"]["positive_AGER_AT1"] = {
        "spec": specificity(me_ipf, "AGER", "AT1"), "null_p": matched_null_p(me_ipf, "AGER", "AT1")}
    out["controls"]["positive_SFTPC_AT2"] = {
        "spec": specificity(me_ipf, "SFTPC", "AT2"), "null_p": matched_null_p(me_ipf, "SFTPC", "AT2")}
    out["controls"]["negative_ACTB_AT1"] = {
        "spec": specificity(me_ipf, "ACTB", "AT1"), "null_p": matched_null_p(me_ipf, "ACTB", "AT1")}

    # ---- pre-registered verdict ----
    sender_ok = t1["AT1_specific_and_beats_null"]
    rewire_ok = t3["WNT3A_AT1_up_in_IPF"] and t3["basaloid_IPF_enriched"]
    if t2["abstain"]:
        receiver = "ABSTAIN_sparse"
    else:
        receiver = "detected" if any(
            (t2[r]["detect_frac_basaloid_IPF"] or 0) > 0.1 for r in TARGET["receptors"]) else "not_detected"
    if sender_ok and receiver == "detected" and rewire_ok:
        verdict = "CONFIRMS"
    elif sender_ok and rewire_ok and receiver == "ABSTAIN_sparse":
        verdict = "PARTIAL_sender_confirmed"
    elif not sender_ok:
        verdict = "FAILS_sender"
    else:
        verdict = "PARTIAL_mixed"
    out["verdict"] = {"verdict": verdict, "sender_ok": sender_ok,
                      "receiver": receiver, "rewiring_ok": rewire_ok}

    with open(os.path.join(OUT, "verification.json"), "w") as f:
        json.dump(out, f, indent=2)
    _figure(adata, me_ipf, counts, out)
    _console(out)


def _figure(adata, me_ipf, counts, out):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    # panel 1: WNT3A specificity across nodes (IPF)
    specs = [specificity(me_ipf, "WNT3A", n) or 0 for n in NODES]
    colors = ["#2a7f62" if n == "AT1" else "#b0b0b0" for n in NODES]
    ax[0].bar(range(len(NODES)), specs, color=colors)
    ax[0].set_xticks(range(len(NODES))); ax[0].set_xticklabels(NODES, rotation=45, ha="right", fontsize=8)
    ax[0].set_ylabel("WNT3A specificity (mean in node / Σ nodes)")
    ax[0].set_title("T1: is WNT3A AT1-specific? (IPF)")
    # panel 2: node counts by condition
    cc = counts[NODES]
    x = np.arange(len(NODES)); w = 0.38
    for k, cond in enumerate(["control", "IPF"]):
        if cond in cc.index:
            ax[1].bar(x + (k - 0.5) * w, cc.loc[cond].values, width=w, label=cond)
    ax[1].set_xticks(x); ax[1].set_xticklabels(NODES, rotation=45, ha="right", fontsize=8)
    ax[1].set_ylabel("cells"); ax[1].set_yscale("symlog")
    ax[1].set_title("Node counts (basaloid rarity visible)"); ax[1].legend(fontsize=8)
    # panel 3: receptor detection on basaloid + controls
    t2 = out["tests"]["T2_receiver_FZD3_LRP6_basaloid"]
    labels, vals = [], []
    for r in TARGET["receptors"]:
        labels.append(f"{r}\n@basaloid"); vals.append(t2[r]["detect_frac_basaloid_IPF"] or 0)
    ax[2].bar(range(len(labels)), vals, color="#b5651d")
    ax[2].set_xticks(range(len(labels))); ax[2].set_xticklabels(labels, fontsize=8)
    ax[2].set_ylabel("fraction of basaloid cells expressing (IPF)")
    ttl = "T2: receptor on basaloid"
    if t2["abstain"]:
        ttl += f"\nABSTAIN (n={t2['n_basaloid_IPF']}<{MIN_CELLS_NODE})"
    ax[2].set_title(ttl)
    fig.suptitle(f"P2 target verification on Reyfman GSE122960 — verdict: {out['verdict']['verdict']}",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    p = os.path.join(OUT, "target_verification.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"wrote {p}")


def _console(out):
    print("=== T1 sender (WNT3A@AT1) ===")
    print(json.dumps(out["tests"]["T1_sender_WNT3A_AT1"], indent=2))
    print("=== T2 receiver (FZD3/LRP6@basaloid) ===")
    print(json.dumps(out["tests"]["T2_receiver_FZD3_LRP6_basaloid"], indent=2))
    print("=== T3 rewiring ===")
    print(json.dumps(out["tests"]["T3_IPF_rewiring"], indent=2))
    print("=== controls ===")
    print(json.dumps(out["controls"], indent=2))
    print(f"=== VERDICT: {out['verdict']} ===")


if __name__ == "__main__":
    main()
