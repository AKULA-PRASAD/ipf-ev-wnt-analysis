"""
Submodel step 1 — per-donor features and targets (both cohorts).

For each cohort, stream the niche cells and compute, per donor:
  - composition: fraction of each niche node
  - per (donor x celltype): cell count + mean log-norm expression of a gene subset
    = target signatures (macrophage profibrotic, myofibroblast activation)
      UNION A-grade ligand genes (WP3) used as communication features.

The fit script assembles sender-only features and recipient targets from these.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from hdt_phase1.scrna import (  # noqa: E402
    read_lines_gz, stream_subset_matrix, normalize_log1p, subject_from_sample,
)

DH = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/hh/wp1_data/h"
DA = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/hh/wp1_data/a"
OUT = os.path.join(ROOT, "results", "submodel")
os.makedirs(OUT, exist_ok=True)

# curated recipient-state signatures (literature: Adams 2020 / Morse 2019 scar-
# associated macrophages; standard myofibroblast contractile markers)
MACRO_PROFIBROTIC = ["SPP1", "TREM2", "GPNMB", "CHI3L1", "PLA2G7", "FABP5",
                     "CD9", "LGMN", "CTSK", "MARCKS"]
MYOFIB_ACTIVATION = ["ACTA2", "TAGLN", "MYL9", "TPM1", "TPM2", "CNN1", "POSTN", "CTGF"]

HAB_NODE = {
    "AT2": "AT2", "Transitional AT2": "AT2", "KRT5-/KRT17+": "AT2_aberrant",
    "AT1": "AT1", "Myofibroblasts": "Myofibroblast",
    "Fibroblasts": "Fibroblast", "PLIN2+ Fibroblasts": "Fibroblast",
    "HAS1 High Fibroblasts": "Fibroblast",
    "Macrophages": "Macrophage", "Proliferating Macrophages": "Macrophage",
    "Endothelial Cells": "Endothelial", "Lymphatic Endothelial Cells": "Endothelial",
}
ADA_NODE = {
    "ATII": "AT2", "Aberrant_Basaloid": "AT2_aberrant", "ATI": "AT1",
    "Myofibroblast": "Myofibroblast", "Fibroblast": "Fibroblast",
    "Macrophage_Alveolar": "Macrophage",
}


def ligand_genes():
    e = pd.read_csv(os.path.join(ROOT, "results", "wp3", "graded_edges.csv"))
    a = e[e.grade == "A"]
    gs = set()
    for lc in a.ligand.astype(str):
        gs.update(lc.split("_"))  # split complexes
    return sorted(gs)


def process(cohort, data_dir, node_map, gene_subset):
    if cohort == "Habermann":
        meta = pd.read_csv(os.path.join(data_dir, "meta.csv.gz"), index_col=0)
        meta["subject_id"] = meta["orig.ident"].map(subject_from_sample)
        meta = meta[meta.Diagnosis.isin(["IPF", "Control"])].copy()
        meta["node"] = meta["celltype"].map(node_map)
        meta = meta[meta.node.notna()]
        bc = np.array(read_lines_gz(os.path.join(data_dir, "barcodes.tsv.gz")))
        genes = np.array(read_lines_gz(os.path.join(data_dir, "genes.tsv.gz")))
        dx_col, subj_col, bc_index = "Diagnosis", "subject_id", meta.index
    else:
        meta = pd.read_csv(os.path.join(data_dir, "meta.txt.gz"), sep="\t")
        meta.columns = [c.strip('"') for c in meta.columns]
        for c in ["CellBarcode_Identity", "CellType_Category", "Manuscript_Identity",
                  "Disease_Identity", "Subject_Identity"]:
            meta[c] = meta[c].astype(str).str.strip('"')
        meta = meta[meta.Disease_Identity.isin(["IPF", "Control"])].copy()
        node = meta["Manuscript_Identity"].map(node_map)
        node = node.where(~((node.isna()) & (meta.CellType_Category == "Endothelial")), "Endothelial")
        meta["node"] = node
        meta = meta[meta.node.notna()]
        gt = pd.read_csv(os.path.join(data_dir, "genes.txt.gz"), sep="\t")
        gt.columns = [c.strip('"') for c in gt.columns]
        genes = gt.iloc[:, 1].astype(str).str.strip('"').values
        bc = np.array([b.strip('"') for b in read_lines_gz(os.path.join(data_dir, "barcodes.txt.gz"))])
        meta = meta.rename(columns={"Disease_Identity": "Diagnosis",
                                    "Subject_Identity": "subject_id"})
        meta = meta.set_index("CellBarcode_Identity")
        dx_col, subj_col, bc_index = "Diagnosis", "subject_id", meta.index

    col_of = {b: i + 1 for i, b in enumerate(bc)}
    meta = meta[bc_index.isin(col_of)] if cohort != "Habermann" else meta[meta.index.isin(col_of)]
    idx = meta.index
    cols = np.array([col_of[b] for b in idx], dtype=np.int64)
    X, kept = stream_subset_matrix(os.path.join(data_dir, "matrix.mtx.gz"), cols,
                                   len(genes), len(bc))
    inv = {c: b for b, c in zip(idx, cols)}
    m = meta.loc[[inv[c] for c in kept]].reset_index(drop=True)
    Xn = normalize_log1p(X)

    # gene subset indices (dedup, first occurrence)
    gpos = {}
    for i, g in enumerate(genes):
        if g not in gpos:
            gpos[g] = i
    sub_genes = [g for g in gene_subset if g in gpos]
    sub_idx = np.array([gpos[g] for g in sub_genes])
    Xsub = np.asarray(Xn[:, sub_idx].todense())  # cells x subset genes (small)
    expr = pd.DataFrame(Xsub, columns=sub_genes)
    expr["subject_id"] = m.subject_id.values
    expr["Diagnosis"] = m.Diagnosis.values
    expr["node"] = m.node.values

    # per donor x celltype: mean expr + cell count
    g = expr.groupby(["subject_id", "Diagnosis", "node"])
    means = g[sub_genes].mean()
    counts = g.size().rename("n_cells")
    dc = means.join(counts).reset_index()
    dc["cohort"] = cohort
    dc.to_csv(os.path.join(OUT, f"{cohort}_donor_celltype_expr.csv"), index=False)

    # composition: fraction of each node among this donor's niche cells
    comp = (expr.groupby(["subject_id", "Diagnosis", "node"]).size()
            .rename("n").reset_index())
    tot = comp.groupby("subject_id")["n"].transform("sum")
    comp["frac"] = comp["n"] / tot
    cpv = comp.pivot_table(index=["subject_id", "Diagnosis"], columns="node",
                           values="frac", fill_value=0.0).reset_index()
    cpv["cohort"] = cohort
    cpv.to_csv(os.path.join(OUT, f"{cohort}_composition.csv"), index=False)
    print(f"[{cohort}] donors={m.subject_id.nunique()} cells={len(m)} "
          f"subset_genes={len(sub_genes)}/{len(gene_subset)}")


def main():
    subset = sorted(set(MACRO_PROFIBROTIC) | set(MYOFIB_ACTIVATION) | set(ligand_genes()))
    print(f"gene subset: {len(subset)} genes (targets + A-grade ligands)")
    process("Habermann", DH, HAB_NODE, subset)
    process("Adams", DA, ADA_NODE, subset)
    print(f"[done] per-donor tables in {OUT}")


if __name__ == "__main__":
    main()
