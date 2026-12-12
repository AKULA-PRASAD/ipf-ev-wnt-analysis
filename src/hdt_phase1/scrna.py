"""
Lightweight single-cell helpers for WP1 (no scanpy dependency).

Everything here is deliberately transparent: memory-safe chunked loading of a
MatrixMarket file, library-size normalisation, highly-variable gene selection,
NMF cell-state programs, and signature scoring for cross-cohort replication.
Keeping it to scipy/sklearn/pandas makes the whole map reproducible from five
well-understood functions.
"""

from __future__ import annotations

import gzip
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp


# --- the five niche cell types, as GSE135893 `celltype` labels ---------------
NICHE_CELLTYPES = {
    "AT2": "AT2", "Transitional AT2": "AT2", "KRT5-/KRT17+": "AT2_aberrant",
    "AT1": "AT1",
    "Macrophages": "Macrophage", "Proliferating Macrophages": "Macrophage",
    "Fibroblasts": "Fibroblast", "Myofibroblasts": "Fibroblast",
    "PLIN2+ Fibroblasts": "Fibroblast", "HAS1 High Fibroblasts": "Fibroblast",
    "Smooth Muscle Cells": "Fibroblast",
    "Endothelial Cells": "Endothelial", "Lymphatic Endothelial Cells": "Endothelial",
}

# lineage (coarse) each niche group belongs to, for composition denominators
NICHE_LINEAGE = {
    "AT2": "Epithelial", "AT2_aberrant": "Epithelial", "AT1": "Epithelial",
    "Macrophage": "Immune",
    "Fibroblast": "Mesenchymal",
    "Endothelial": "Endothelial",
}


def read_lines_gz(path: str) -> List[str]:
    with gzip.open(path, "rt") as f:
        return [ln.rstrip("\n") for ln in f]


def stream_subset_matrix(
    mtx_gz: str,
    keep_cols_1based: np.ndarray,
    n_genes: int,
    n_cols_total: int,
    chunksize: int = 20_000_000,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Stream a genes x cells MatrixMarket .mtx.gz and return a cells x genes CSR
    for only the requested columns (1-based cell indices), without ever holding
    the whole matrix in memory.

    Returns (X  [n_keep x n_genes], kept_cols_sorted [1-based]).
    """
    keep_cols_1based = np.asarray(keep_cols_1based, dtype=np.int64)
    keep_sorted = np.sort(keep_cols_1based)
    # boolean membership lookup over 1..n_cols_total
    is_target = np.zeros(n_cols_total + 1, dtype=bool)
    is_target[keep_sorted] = True
    # compact remap: original 1-based col -> new 0-based row in output
    remap = np.full(n_cols_total + 1, -1, dtype=np.int64)
    remap[keep_sorted] = np.arange(keep_sorted.size, dtype=np.int64)

    g_all, c_all, v_all = [], [], []
    reader = pd.read_csv(
        mtx_gz, sep=r"\s+", skiprows=3, header=None,
        names=["g", "c", "v"], dtype={"g": np.int32, "c": np.int32, "v": np.int32},
        chunksize=chunksize, engine="c",
    )
    for chunk in reader:
        c = chunk["c"].to_numpy()
        mask = is_target[c]
        if not mask.any():
            continue
        g_all.append(chunk["g"].to_numpy()[mask])
        c_all.append(c[mask])
        v_all.append(chunk["v"].to_numpy()[mask])

    g = np.concatenate(g_all)       # 1-based gene row
    c = np.concatenate(c_all)       # 1-based cell col
    v = np.concatenate(v_all).astype(np.float32)
    rows = remap[c]                 # 0-based cell index in output
    cols = g - 1                    # 0-based gene index
    X = sp.csr_matrix((v, (rows, cols)), shape=(keep_sorted.size, n_genes))
    return X, keep_sorted


def normalize_log1p(X: sp.csr_matrix, target: float = 1e4) -> sp.csr_matrix:
    """Library-size normalise each cell to `target` counts, then log1p."""
    X = X.tocsr().astype(np.float32)
    counts = np.asarray(X.sum(axis=1)).ravel()
    counts[counts == 0] = 1.0
    scale = (target / counts).astype(np.float32)
    D = sp.diags(scale)
    Xn = D @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def highly_variable_genes(Xn: sp.csr_matrix, n_top: int = 2000) -> np.ndarray:
    """Pick top-n genes by variance of log-normalised expression. Returns idx."""
    mean = np.asarray(Xn.mean(axis=0)).ravel()
    sq = np.asarray(Xn.multiply(Xn).mean(axis=0)).ravel()
    var = sq - mean ** 2
    n_top = min(n_top, (var > 0).sum())
    return np.argsort(var)[::-1][:n_top]


def nmf_programs(Xn_sub: sp.csr_matrix, k: int, seed: int = 0):
    """
    NMF cell-state programs on a (cells x genes_hvg) log-normalised matrix.
    Returns (W [cells x k usage], H [k x genes loadings]).
    """
    from sklearn.decomposition import NMF
    model = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=400,
                beta_loss="frobenius")
    W = model.fit_transform(Xn_sub)
    H = model.components_
    return W, H, model.reconstruction_err_


def signature_score(Xn: sp.csr_matrix, gene_idx: Sequence[int]) -> np.ndarray:
    """Mean log-normalised expression of a gene set per cell (simple, robust)."""
    gene_idx = np.asarray(list(gene_idx), dtype=np.int64)
    if gene_idx.size == 0:
        return np.zeros(Xn.shape[0], dtype=np.float32)
    return np.asarray(Xn[:, gene_idx].mean(axis=1)).ravel()


def subject_from_sample(sample: str) -> str:
    """Collapse paired samples to one subject (ILD59-1/ILD59-2 -> ILD59)."""
    import re
    m = re.match(r"^(ILD\d+)-\d+$", str(sample))
    return m.group(1) if m else str(sample)
