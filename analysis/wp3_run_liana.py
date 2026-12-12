"""
WP3 step 1 — consensus ligand-receptor inference (LIANA rank_aggregate).

Builds an AnnData per cohort over the niche cell-type nodes, then runs the
consensus LR method for IPF and Control separately, in both cohorts. Saves the
raw results and the per-node mean-expression tables that the expression-matched
null (step 2) needs.

Niche nodes: AT2, AT2_aberrant, AT1, Myofibroblast, Fibroblast, Macrophage,
Endothelial. Large nodes are subsampled per condition for balanced, tractable
inference (noted as a limit).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import liana as li

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from hdt_phase1.scrna import (  # noqa: E402
    read_lines_gz, stream_subset_matrix, normalize_log1p, subject_from_sample,
)

DH = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/hh/wp1_data/h"
DA = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/hh/wp1_data/a"
OUT = os.path.join(ROOT, "results", "wp3")
os.makedirs(OUT, exist_ok=True)

SUBSAMPLE = 1500     # max cells per node per condition
N_PERMS = 100
MIN_CELLS = 25
SEED = 0

# fine cell type -> niche node, per cohort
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
    # endothelial handled via CellType_Category below
}


def build_habermann():
    meta = pd.read_csv(os.path.join(DH, "meta.csv.gz"), index_col=0)
    meta["subject_id"] = meta["orig.ident"].map(subject_from_sample)
    meta = meta[meta.Diagnosis.isin(["IPF", "Control"])].copy()
    meta["node"] = meta["celltype"].map(HAB_NODE)
    meta = meta[meta.node.notna()]
    barcodes = np.array(read_lines_gz(os.path.join(DH, "barcodes.tsv.gz")))
    genes = np.array(read_lines_gz(os.path.join(DH, "genes.tsv.gz")))
    col_of = {b: i + 1 for i, b in enumerate(barcodes)}
    meta = meta[meta.index.isin(col_of)]
    cols = np.array([col_of[b] for b in meta.index], dtype=np.int64)
    X, kept = stream_subset_matrix(os.path.join(DH, "matrix.mtx.gz"), cols, len(genes), len(barcodes))
    inv = {c: b for b, c in zip(meta.index, cols)}
    obs = meta.loc[[inv[c] for c in kept], ["Diagnosis", "node", "subject_id"]].reset_index(drop=True)
    return make_adata(X, genes, obs)


def build_adams():
    meta = pd.read_csv(os.path.join(DA, "meta.txt.gz"), sep="\t")
    meta.columns = [c.strip('"') for c in meta.columns]
    for c in ["CellBarcode_Identity", "CellType_Category", "Manuscript_Identity",
              "Disease_Identity", "Subject_Identity"]:
        meta[c] = meta[c].astype(str).str.strip('"')
    meta = meta[meta.Disease_Identity.isin(["IPF", "Control"])].copy()
    node = meta["Manuscript_Identity"].map(ADA_NODE)
    node = node.where(~((node.isna()) & (meta.CellType_Category == "Endothelial")), "Endothelial")
    meta["node"] = node
    meta = meta[meta.node.notna()]
    genes_tbl = pd.read_csv(os.path.join(DA, "genes.txt.gz"), sep="\t")
    genes_tbl.columns = [c.strip('"') for c in genes_tbl.columns]
    gsym = genes_tbl.iloc[:, 1].astype(str).str.strip('"').values
    barcodes = np.array([b.strip('"') for b in read_lines_gz(os.path.join(DA, "barcodes.txt.gz"))])
    col_of = {b: i + 1 for i, b in enumerate(barcodes)}
    meta = meta[meta.CellBarcode_Identity.isin(col_of)]
    cols = np.array([col_of[b] for b in meta.CellBarcode_Identity], dtype=np.int64)
    X, kept = stream_subset_matrix(os.path.join(DA, "matrix.mtx.gz"), cols, len(gsym), len(barcodes))
    inv = {c: b for b, c in zip(meta.CellBarcode_Identity, cols)}
    m = meta.set_index("CellBarcode_Identity").loc[[inv[c] for c in kept]]
    obs = pd.DataFrame({"Diagnosis": m.Disease_Identity.values, "node": m.node.values,
                        "subject_id": m.Subject_Identity.values})
    # collapse duplicate gene symbols (keep first) for a clean var index
    return make_adata(X, gsym, obs, dedup=True)


def make_adata(X, genes, obs, dedup=False):
    genes = np.asarray(genes, dtype=object)
    if dedup:
        seen = {}
        keep_idx = []
        for i, g in enumerate(genes):
            if g not in seen:
                seen[g] = True
                keep_idx.append(i)
        keep_idx = np.array(keep_idx)
        X = X[:, keep_idx]
        genes = genes[keep_idx]
    Xn = normalize_log1p(X)
    a = ad.AnnData(X=Xn, obs=obs.reset_index(drop=True),
                   var=pd.DataFrame(index=pd.Index(genes, name="gene")))
    a.var_names_make_unique()
    return a


def subsample(adata, rng):
    idx = []
    for node, g in adata.obs.groupby("node"):
        ii = g.index.to_numpy()
        if len(ii) > SUBSAMPLE:
            ii = rng.choice(ii, SUBSAMPLE, replace=False)
        idx.append(ii)
    idx = np.concatenate(idx)
    return adata[np.sort(idx)].copy()


def run_cohort(adata, cohort):
    rng = np.random.default_rng(SEED)
    # save per-node mean expression (per condition) for the null
    for cond in ["IPF", "Control"]:
        sub = adata[adata.obs.Diagnosis == cond].copy()
        sub = subsample(sub, rng)
        counts = sub.obs.node.value_counts().to_dict()
        print(f"[{cohort}/{cond}] cells={sub.n_obs} nodes={counts}")
        res = li.mt.rank_aggregate(
            sub, groupby="node", resource_name="consensus", expr_prop=0.1,
            min_cells=MIN_CELLS, use_raw=False, n_perms=N_PERMS, seed=SEED,
            inplace=False, verbose=False)
        if res is None:
            res = sub.uns["liana_res"]
        res["cohort"] = cohort
        res["condition"] = cond
        res.to_csv(os.path.join(OUT, f"liana_{cohort}_{cond}.csv"), index=False)
        print(f"[{cohort}/{cond}] edges returned: {len(res)}  cols={list(res.columns)[:8]}...")
        # mean expression per node for null
        me = node_mean_expression(sub)
        me.to_csv(os.path.join(OUT, f"meanexpr_{cohort}_{cond}.csv.gz"))


def node_mean_expression(adata):
    df = {}
    X = adata.X.tocsr()
    nodes = adata.obs["node"].to_numpy()
    for node in pd.unique(nodes):
        mask = np.flatnonzero(nodes == node)
        df[str(node)] = np.asarray(X[mask].mean(axis=0)).ravel()
    return pd.DataFrame(df, index=adata.var_names.astype(str))


def main():
    print("=== building Habermann AnnData ===")
    ah = build_habermann()
    print(f"Habermann: {ah.n_obs} cells x {ah.n_vars} genes; nodes={ah.obs.node.value_counts().to_dict()}")
    run_cohort(ah, "Habermann")
    del ah

    print("\n=== building Adams AnnData ===")
    aa = build_adams()
    print(f"Adams: {aa.n_obs} cells x {aa.n_vars} genes; nodes={aa.obs.node.value_counts().to_dict()}")
    run_cohort(aa, "Adams")
    print(f"\n[done] raw LIANA results in {OUT}")


if __name__ == "__main__":
    main()
