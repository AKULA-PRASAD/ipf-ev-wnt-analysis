"""
WP1 — build the donor-level cell-state map of the IPF alveolar niche (Habermann).

Steps
  1. Load per-cell metadata; keep Diagnosis in {IPF, Control}; add subject_id
     (paired samples collapsed; leakage control).
  2. Stream the genes x cells matrix, subsetting to those cells (memory-safe).
  3. Re-verify author QC (>=1000 genes/cell, <25% mito) rather than trusting it.
  4. Composition map: per-subject fractions of each niche cell group within its
     lineage; IPF-vs-control shift with a subject-level test.
  5. NMF cell-state programs per lineage; per-subject program usage.
  6. Save everything to results/wp1/, plus program gene-signatures for the
     cross-cohort replication step.

Honest by construction: WP1 describes and grounds Layer 1; it makes no
predictive claim. Limits (end-stage bias, AT1 scarcity, pan-macrophage label)
are recorded in the QC report and the results doc.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from hdt_phase1.scrna import (  # noqa: E402
    NICHE_CELLTYPES, NICHE_LINEAGE, read_lines_gz, stream_subset_matrix,
    normalize_log1p, highly_variable_genes, nmf_programs, subject_from_sample,
)

DATA = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/hh/wp1_data/h"
OUT = os.path.join(ROOT, "results", "wp1")
os.makedirs(OUT, exist_ok=True)

NMF_K = {"Epithelial": 8, "Mesenchymal": 6, "Endothelial": 5, "Immune": 8}
SEED = 0


def main():
    # ---- 1. metadata -------------------------------------------------------
    meta = pd.read_csv(os.path.join(DATA, "meta.csv.gz"), index_col=0)
    meta.index.name = "barcode"
    meta["subject_id"] = meta["orig.ident"].map(subject_from_sample)
    keep = meta[meta["Diagnosis"].isin(["IPF", "Control"])].copy()
    print(f"[meta] total annotated={len(meta)}  IPF+Control={len(keep)}")
    print(f"[meta] subjects: IPF={keep[keep.Diagnosis=='IPF'].subject_id.nunique()}"
          f"  Control={keep[keep.Diagnosis=='Control'].subject_id.nunique()}")

    # ---- 2. map barcodes -> matrix columns, stream subset ------------------
    barcodes = np.array(read_lines_gz(os.path.join(DATA, "barcodes.tsv.gz")))
    genes = np.array(read_lines_gz(os.path.join(DATA, "genes.tsv.gz")))
    n_genes, n_cols = len(genes), len(barcodes)
    col_of = {b: i + 1 for i, b in enumerate(barcodes)}  # 1-based
    present = keep.index[keep.index.isin(col_of)]
    missing = len(keep) - len(present)
    keep = keep.loc[present]
    target_cols = np.array([col_of[b] for b in keep.index], dtype=np.int64)
    print(f"[subset] target cells={len(target_cols)}  (barcodes missing from matrix={missing})")

    X, kept_sorted = stream_subset_matrix(
        os.path.join(DATA, "matrix.mtx.gz"), target_cols, n_genes, n_cols)
    # reorder metadata to match kept_sorted (ascending column order)
    inv = {c: b for b, c in zip(keep.index, target_cols)}
    cells = keep.loc[[inv[c] for c in kept_sorted]].reset_index()
    assert X.shape[0] == len(cells), (X.shape, len(cells))
    print(f"[subset] matrix X = {X.shape[0]} cells x {X.shape[1]} genes  nnz={X.nnz}")

    # ---- 3. QC re-check ----------------------------------------------------
    n_genes_per_cell = np.asarray((X > 0).sum(axis=1)).ravel()
    counts_per_cell = np.asarray(X.sum(axis=1)).ravel()
    qc = {
        "cells": int(X.shape[0]),
        "genes_per_cell_min": int(n_genes_per_cell.min()),
        "genes_per_cell_median": float(np.median(n_genes_per_cell)),
        "cells_below_1000_genes": int((n_genes_per_cell < 1000).sum()),
        "percent_mt_max_in_meta": float(cells["percent.mt"].max()),
        "cells_above_25pct_mt": int((cells["percent.mt"] > 25).sum()),
        "barcodes_missing_from_matrix": int(missing),
    }
    print(f"[qc] genes/cell median={qc['genes_per_cell_median']:.0f} "
          f"min={qc['genes_per_cell_min']}  <1000:{qc['cells_below_1000_genes']}  "
          f">25%mt:{qc['cells_above_25pct_mt']}")

    # ---- 4. composition map -----------------------------------------------
    cells["niche_group"] = cells["celltype"].map(NICHE_CELLTYPES)
    cells["lineage_coarse"] = cells["population"]  # 4-lineage coarse label

    # per-subject fraction of each niche group within its coarse lineage
    rows = []
    for sid, g in cells.groupby("subject_id"):
        dx = g["Diagnosis"].iloc[0]
        for ng, lineage in NICHE_LINEAGE.items():
            denom = (g["lineage_coarse"] == lineage).sum()
            num = (g["niche_group"] == ng).sum()
            rows.append({"subject_id": sid, "Diagnosis": dx, "niche_group": ng,
                         "lineage": lineage, "n_group": int(num),
                         "n_lineage": int(denom),
                         "frac_of_lineage": (num / denom) if denom else np.nan})
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(OUT, "composition_by_subject.csv"), index=False)

    # IPF vs control shift per niche group (subject-level fractions)
    summ = []
    for ng in NICHE_LINEAGE:
        sub = comp[comp.niche_group == ng].dropna(subset=["frac_of_lineage"])
        ipf = sub[sub.Diagnosis == "IPF"]["frac_of_lineage"].values
        ctl = sub[sub.Diagnosis == "Control"]["frac_of_lineage"].values
        p = np.nan
        if len(ipf) >= 3 and len(ctl) >= 3:
            try:
                p = float(mannwhitneyu(ipf, ctl, alternative="two-sided").pvalue)
            except ValueError:
                p = np.nan
        summ.append({
            "niche_group": ng,
            "median_frac_IPF": float(np.median(ipf)) if len(ipf) else np.nan,
            "median_frac_Control": float(np.median(ctl)) if len(ctl) else np.nan,
            "direction": ("up_in_IPF" if len(ipf) and len(ctl)
                          and np.median(ipf) > np.median(ctl) else "down_in_IPF"),
            "mannwhitney_p": p, "n_IPF_subj": int(len(ipf)), "n_Control_subj": int(len(ctl)),
        })
    comp_summary = pd.DataFrame(summ)
    comp_summary.to_csv(os.path.join(OUT, "composition_summary.csv"), index=False)
    print("[composition] IPF-vs-control shifts:")
    print(comp_summary.to_string(index=False))

    # ---- 5. NMF cell-state programs per lineage ---------------------------
    Xn = normalize_log1p(X)
    programs = {}
    usage_tables = {}
    for lineage, k in NMF_K.items():
        idx = np.where(cells["lineage_coarse"].values == lineage)[0]
        if idx.size < 50:
            print(f"[nmf] {lineage}: only {idx.size} cells, skipping")
            continue
        Xl = Xn[idx]
        hvg = highly_variable_genes(Xl, n_top=2000)
        W, H, err = nmf_programs(Xl[:, hvg], k=k, seed=SEED)
        # top genes per program
        prog = {}
        for j in range(k):
            top = np.argsort(H[j])[::-1][:30]
            prog[f"{lineage}_P{j+1}"] = [genes[hvg[t]] for t in top]
        programs[lineage] = prog
        # per-subject mean usage, by diagnosis
        usage = pd.DataFrame(W, columns=list(prog.keys()))
        usage["subject_id"] = cells["subject_id"].values[idx]
        usage["Diagnosis"] = cells["Diagnosis"].values[idx]
        by_subj = usage.groupby(["subject_id", "Diagnosis"]).mean().reset_index()
        by_subj.to_csv(os.path.join(OUT, f"program_usage_by_subject_{lineage}.csv"),
                       index=False)
        usage_tables[lineage] = by_subj
        print(f"[nmf] {lineage}: {idx.size} cells, k={k}, recon_err={err:.1f}")

    # save program signatures for Adams replication
    with open(os.path.join(OUT, "habermann_programs.json"), "w") as f:
        json.dump(programs, f, indent=2)
    with open(os.path.join(OUT, "qc_report.json"), "w") as f:
        json.dump(qc, f, indent=2)

    # cache normalized niche matrix info for the report figure
    np.save(os.path.join(OUT, "_cells_index.npy"), cells.index.values)
    print(f"\n[done] outputs in {OUT}")


if __name__ == "__main__":
    main()
