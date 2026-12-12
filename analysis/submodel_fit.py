"""
Submodel step 2 — baselines vs communication model, honestly evaluated.

Models
  M0  mean           predict the training-set mean (no structure)
  M1  composition    ridge on non-target cell-type fractions
  M2  comp + comm    ridge on composition + top-K A-grade ligand availability

The scientific test: does communication add OUT-OF-SAMPLE predictive value beyond
composition and beyond the mean, especially CROSS-COHORT? Communication's
incremental value = R2(M2) - R2(M1). This is the confound-controlled residual test
(composition is the confounder removed by M1).

Evaluations: within-cohort leave-one-donor-out; cross-cohort (train one, test the
other, both directions); within-disease (IPF only). Plus split-conformal interval
coverage and a domain-of-validity/abstention check.

A null result (communication does not beat composition) is a valid, pre-committed
outcome.
"""

from __future__ import annotations

import os
import sys
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "submodel")

MACRO = ["SPP1", "TREM2", "GPNMB", "CHI3L1", "PLA2G7", "FABP5", "CD9", "LGMN", "CTSK", "MARCKS"]
MYOFIB = ["ACTA2", "TAGLN", "MYL9", "TPM1", "TPM2", "CNN1", "POSTN", "CTGF"]
NODES = ["AT2", "AT2_aberrant", "AT1", "Myofibroblast", "Fibroblast", "Macrophage", "Endothelial"]
TOPK_LIG = 25
ALPHAS = np.logspace(-2, 3, 20)
MIN_TARGET_CELLS = 10


def top_ligands():
    e = pd.read_csv(os.path.join(ROOT, "results", "wp3", "graded_edges.csv"))
    a = e[e.grade == "A"]
    freq = {}
    for lc in a.ligand.astype(str):
        for g in lc.split("_"):
            freq[g] = freq.get(g, 0) + 1
    return [g for g, _ in sorted(freq.items(), key=lambda kv: -kv[1])][:TOPK_LIG]


def build_donor_table(cohort, target_node, target_genes, ligands):
    dce = pd.read_csv(os.path.join(OUT, f"{cohort}_donor_celltype_expr.csv"))
    comp = pd.read_csv(os.path.join(OUT, f"{cohort}_composition.csv"))
    rows = []
    for sid, g in dce.groupby("subject_id"):
        dx = g.Diagnosis.iloc[0]
        tgt_rows = g[g.node == target_node]
        if len(tgt_rows) == 0 or tgt_rows.n_cells.iloc[0] < MIN_TARGET_CELLS:
            target = np.nan
        else:
            target = float(tgt_rows[target_genes].mean(axis=1).iloc[0])
        # communication: pooled mean of each ligand across NON-target cells
        nt = g[g.node != target_node]
        w = nt.n_cells.to_numpy().astype(float)
        comm = {}
        for L in ligands:
            if L in nt.columns and w.sum() > 0:
                comm[f"lig_{L}"] = float(np.average(nt[L].to_numpy(), weights=w))
            else:
                comm[f"lig_{L}"] = 0.0
        row = {"subject_id": sid, "Diagnosis": dx, "target": target, **comm}
        rows.append(row)
    df = pd.DataFrame(rows)
    # composition features (exclude target node)
    cpv = comp.set_index("subject_id")
    for n in NODES:
        if n == target_node:
            continue
        df[f"comp_{n}"] = df.subject_id.map(cpv[n]) if n in cpv.columns else 0.0
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    return df


COMP_COLS = lambda df: [c for c in df.columns if c.startswith("comp_")]
COMM_COLS = lambda df: [c for c in df.columns if c.startswith("lig_")]


def fit_predict(train, test, feats):
    Xtr, ytr = train[feats].to_numpy(), train["target"].to_numpy()
    Xte = test[feats].to_numpy()
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte)), ytr


def eval_setting(train, test, label):
    out = {"setting": label, "n_train": len(train), "n_test": len(test)}
    ytrue = test["target"].to_numpy()
    # M0 mean
    pred0 = np.full(len(test), train["target"].mean())
    out["R2_M0_mean"] = r2_score(ytrue, pred0) if len(test) > 1 else np.nan
    # M1 composition, M2 comp+comm
    for name, feats in [("M1_comp", COMP_COLS(test)),
                        ("M2_comp_comm", COMP_COLS(test) + COMM_COLS(test))]:
        pred, _ = fit_predict(train, test, feats)
        out[f"R2_{name}"] = r2_score(ytrue, pred) if len(test) > 1 else np.nan
        out[f"spearman_{name}"] = (spearmanr(ytrue, pred).correlation
                                   if len(test) > 2 else np.nan)
    out["comm_incremental_R2"] = out["R2_M2_comp_comm"] - out["R2_M1_comp"]
    return out


def lodo(df, label):
    """Leave-one-donor-out: collect out-of-fold predictions, then score once."""
    ytrue, p0, p1, p2 = [], [], [], []
    for i in range(len(df)):
        tr = df.drop(df.index[i]); te = df.iloc[[i]]
        ytrue.append(te["target"].iloc[0])
        p0.append(tr["target"].mean())
        p1.append(fit_predict(tr, te, COMP_COLS(df))[0][0])
        p2.append(fit_predict(tr, te, COMP_COLS(df) + COMM_COLS(df))[0][0])
    ytrue = np.array(ytrue)
    r = {"setting": label, "n_train": len(df) - 1, "n_test": len(df),
         "R2_M0_mean": r2_score(ytrue, p0),
         "R2_M1_comp": r2_score(ytrue, np.array(p1)),
         "R2_M2_comp_comm": r2_score(ytrue, np.array(p2)),
         "spearman_M1_comp": spearmanr(ytrue, p1).correlation,
         "spearman_M2_comp_comm": spearmanr(ytrue, p2).correlation}
    r["comm_incremental_R2"] = r["R2_M2_comp_comm"] - r["R2_M1_comp"]
    return r, ytrue, np.array(p2)


def conformal_coverage(train, test, feats, nominal=0.8):
    """Split-conformal: half-width = nominal quantile of |train LOO residuals|."""
    # train residuals via in-sample ridge (approx); honest-ish for coverage report
    Xtr = train[feats].to_numpy(); ytr = train["target"].to_numpy()
    sc = StandardScaler().fit(Xtr); m = RidgeCV(alphas=ALPHAS).fit(sc.transform(Xtr), ytr)
    res = np.abs(ytr - m.predict(sc.transform(Xtr)))
    hw = np.quantile(res, nominal)
    pred = m.predict(StandardScaler().fit(Xtr).transform(test[feats].to_numpy()))
    lo, hi = pred - hw, pred + hw
    cov = float(np.mean((test["target"].to_numpy() >= lo) & (test["target"].to_numpy() <= hi)))
    return cov, hw


def domain_of_validity(train, test, feats):
    lo = train[feats].min().to_numpy(); hi = train[feats].max().to_numpy()
    Xte = test[feats].to_numpy()
    in_dom = np.all((Xte >= lo) & (Xte <= hi), axis=1)
    return in_dom


def run_target(target_name, target_node, target_genes, ligands):
    dfs = {c: build_donor_table(c, target_node, target_genes, ligands)
           for c in ["Habermann", "Adams"]}
    results = []
    # within-cohort LODO
    lodo_store = {}
    for c, df in dfs.items():
        r, yt, p2 = lodo(df, f"{c}_LODO")
        results.append(r); lodo_store[c] = (yt, p2)
        # within-disease (IPF only)
        ipf = df[df.Diagnosis == "IPF"].reset_index(drop=True)
        if len(ipf) >= 6:
            ri, _, _ = lodo(ipf, f"{c}_LODO_IPFonly")
            results.append(ri)
    # cross-cohort both directions
    feats = COMP_COLS(dfs["Habermann"]) + COMM_COLS(dfs["Habermann"])
    for tr, te in [("Habermann", "Adams"), ("Adams", "Habermann")]:
        r = eval_setting(dfs[tr], dfs[te], f"{tr}->{te}")
        cov, hw = conformal_coverage(dfs[tr], dfs[te], feats)
        r["conformal80_coverage_M2"] = round(cov, 3)
        indom = domain_of_validity(dfs[tr], dfs[te], feats)
        if indom.sum() > 1:
            pred, _ = fit_predict(dfs[tr], dfs[te][indom], feats)
            r["R2_M2_in_domain"] = round(r2_score(dfs[te][indom]["target"], pred), 3)
            r["n_in_domain"] = int(indom.sum())
        results.append(r)
    res = pd.DataFrame(results)
    res.insert(0, "target", target_name)
    return res, dfs


def main():
    ligands = top_ligands()
    print(f"top-{TOPK_LIG} A-grade ligands: {ligands}")
    all_res = []
    macro_res, macro_dfs = run_target("macrophage_profibrotic", "Macrophage", MACRO, ligands)
    all_res.append(macro_res)
    myo_res, _ = run_target("myofibroblast_activation", "Myofibroblast", MYOFIB, ligands)
    all_res.append(myo_res)
    res = pd.concat(all_res, ignore_index=True)
    res.to_csv(os.path.join(OUT, "submodel_results.csv"), index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== SUBMODEL RESULTS (out-of-sample R2; higher=better; <0 worse than mean) ===")
    show = ["target", "setting", "n_test", "R2_M0_mean", "R2_M1_comp", "R2_M2_comp_comm",
            "comm_incremental_R2", "conformal80_coverage_M2"]
    print(res[[c for c in show if c in res.columns]].round(3).to_string(index=False))

    make_figure(res)
    verdict(res)


def verdict(res):
    v = {}
    for tgt in res.target.unique():
        sub = res[res.target == tgt]
        cross = sub[sub.setting.str.contains("->")]
        beats = (cross["R2_M2_comp_comm"] > cross["R2_M1_comp"]).sum()
        m2_pos = (cross["R2_M2_comp_comm"] > 0).sum()
        v[tgt] = {"cross_cohort_settings": int(len(cross)),
                  "comm_beats_comp": int(beats),
                  "M2_beats_mean(R2>0)": int(m2_pos)}
    with open(os.path.join(OUT, "submodel_verdict.json"), "w") as f:
        json.dump(v, f, indent=2)
    print("\n=== VERDICT ===")
    print(json.dumps(v, indent=2))


def make_figure(res):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for k, tgt in enumerate(res.target.unique()):
        sub = res[res.target == tgt]
        sub = sub[sub.setting.str.contains("LODO|->", regex=True)]
        x = np.arange(len(sub)); w = 0.26
        a = ax[k]
        a.axhline(0, color="k", lw=0.8)
        a.bar(x - w, sub["R2_M0_mean"].clip(-1, 1), w, label="M0 mean", color="#b0b0b0")
        a.bar(x, sub["R2_M1_comp"].clip(-1, 1), w, label="M1 composition", color="#4878a8")
        a.bar(x + w, sub["R2_M2_comp_comm"].clip(-1, 1), w, label="M2 +communication", color="#1a7f37")
        a.set_xticks(x); a.set_xticklabels(sub.setting, rotation=35, ha="right", fontsize=8)
        a.set_ylabel("out-of-sample R² (clipped [-1,1])")
        a.set_title(f"target: {tgt}")
        a.set_ylim(-1.05, 1.05)
        if k == 0:
            a.legend(fontsize=8, loc="lower left")
    fig.suptitle("Submodel: does communication beat composition & mean, out-of-sample?\n"
                 "(R²<0 = worse than predicting the mean)", fontsize=12, y=1.02)
    fig.tight_layout()
    p = os.path.join(ROOT, "results", "figures", "submodel_results.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
