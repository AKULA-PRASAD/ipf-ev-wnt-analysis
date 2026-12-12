"""
WP2-spatial: does the aberrant basaloid state spatially co-localize with its
WP3-inferred ECM / myofibroblast senders, beyond chance?

Tests the "adjacency assumed" limitation of the WP3 communication map against
real public Visium spatial data (GSE292956: 3 donor + 2 IPF end-stage explant
lungs). Two association tests per section, each against a permutation null and an
abundance-matched control program (L4 baselines, L2 falsify-first, L5 per-section
leakage control, L10 honest limits):

  (A) co-occurrence  : Spearman(receiver_score, sender_score) across spots
  (B) neighbourhood  : Spearman(receiver_score at spot, mean sender_score of the
                       spot's spatial hex-neighbours)  -- the actual spatial test

Input : per-sample spaceranger `outs` extracted under $WP2/ext/<sample>/
        (filtered_feature_bc_matrix/{matrix.mtx.gz,features.tsv.gz,barcodes.tsv.gz}
         and spatial/tissue_positions.csv)
Output: results/wp2_spatial/colocalization.{json,md} + figure
"""
from __future__ import annotations
import gzip, io, json, os
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WP2 = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/wp2_spatial"
EXT = os.path.join(WP2, "ext")
OUT = os.path.join(ROOT, "results", "wp2_spatial")
os.makedirs(OUT, exist_ok=True)

RNG = np.random.default_rng(0)
N_PERM = 2000

# --- signatures (reused from submodel_build_features.py + aberrant basaloid core)
RECEIVER = ["KRT17", "CDKN1A", "CDKN2A", "GDF15", "EPHB2", "ITGB8", "SFN",
            "MMP7", "PTGS2", "COL17A1"]            # KRT5-/KRT17+ aberrant basaloid
MYOFIB = ["ACTA2", "TAGLN", "MYL9", "TPM1", "TPM2", "CNN1", "POSTN", "CTGF"]
ECM = ["COL1A1", "COL1A2", "COL3A1", "CTHRC1", "FN1", "TNC", "MDK", "LUM", "DCN"]
SENDER = MYOFIB + ECM                              # ECM-integrin / myofibroblast senders
MACRO = ["SPP1", "TREM2", "GPNMB", "CHI3L1", "PLA2G7", "FABP5", "CD9", "LGMN",
         "CTSK", "MARCKS"]                         # secondary receiver (contrast)

SAMPLES = {
    "cc0005-19": "Donor", "cc003-20": "Donor", "cc07_18": "Donor",
    "BB22_005": "IPF", "BB22_19": "IPF",
}


def load_sample(sample: str):
    d = os.path.join(EXT, sample)
    mdir = os.path.join(d, "filtered_feature_bc_matrix")
    M = mmread(os.path.join(mdir, "matrix.mtx.gz")).tocsc()   # genes x spots
    with gzip.open(os.path.join(mdir, "features.tsv.gz"), "rt") as f:
        feats = [ln.rstrip("\n").split("\t") for ln in f]
    genes = [r[1] if len(r) > 1 else r[0] for r in feats]     # gene symbol col
    with gzip.open(os.path.join(mdir, "barcodes.tsv.gz"), "rt") as f:
        barcodes = [ln.strip() for ln in f]
    # tissue positions
    tp_path = os.path.join(d, "spatial", "tissue_positions.csv")
    tp = pd.read_csv(tp_path)
    # normalise column names across spaceranger versions
    cols = {c.lower().strip(): c for c in tp.columns}
    if "barcode" not in cols:  # headerless variant
        tp = pd.read_csv(tp_path, header=None,
                         names=["barcode", "in_tissue", "array_row", "array_col",
                                "pxl_row_in_fullres", "pxl_col_in_fullres"])
    tp = tp.rename(columns={c: c.lower().strip() for c in tp.columns})
    tp = tp.set_index("barcode")
    return M, np.array(genes), np.array(barcodes), tp


def normalize(M):
    # CPM-like per spot (column), log1p; return spots x genes dense-ish via csr
    col = np.asarray(M.sum(axis=0)).ravel()
    col[col == 0] = 1.0
    Mn = M.multiply(1e4 / col)          # genes x spots
    Mn = Mn.log1p() if hasattr(Mn, "log1p") else Mn
    # scipy sparse has no log1p on COO reliably; do it on data
    Mn = Mn.tocsc()
    Mn.data = np.log1p(Mn.data)
    return Mn


def score(Mn, genes, sig):
    idx = [i for i, g in enumerate(genes) if g in set(sig)]
    present = [genes[i] for i in idx]
    if not idx:
        return None, present
    sub = Mn[idx, :].toarray()          # (n_sig, n_spots)
    # z-score each gene across spots, then average
    mu = sub.mean(axis=1, keepdims=True)
    sd = sub.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    z = (sub - mu) / sd
    return z.mean(axis=0), present       # (n_spots,)


def abundance_matched_control(Mn, genes, sig_present, n_sets=20):
    """Random gene sets matched to the sender genes' mean-expression deciles."""
    mean_expr = np.asarray(Mn.mean(axis=1)).ravel()
    order = np.argsort(mean_expr)
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    sig_idx = [i for i, g in enumerate(genes) if g in set(sig_present)]
    ctrl_scores = []
    for _ in range(n_sets):
        picks = []
        for si in sig_idx:
            lo, hi = max(0, rank[si] - 200), min(len(order), rank[si] + 200)
            cand = order[lo:hi]
            picks.append(RNG.choice(cand))
        sub = Mn[picks, :].toarray()
        mu = sub.mean(axis=1, keepdims=True); sd = sub.std(axis=1, keepdims=True)
        sd[sd == 0] = 1.0
        ctrl_scores.append(((sub - mu) / sd).mean(axis=0))
    return ctrl_scores


def hex_neighbors(tp_sub):
    """Visium hex adjacency by array coords: (r±1,c±1) and (r,c±2)."""
    rc = {(int(r), int(c)): i for i, (r, c) in
          enumerate(zip(tp_sub["array_row"], tp_sub["array_col"]))}
    nbrs = [[] for _ in range(len(tp_sub))]
    offs = [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -2), (0, 2)]
    for (r, c), i in rc.items():
        for dr, dc in offs:
            j = rc.get((r + dr, c + dc))
            if j is not None:
                nbrs[i].append(j)
    return nbrs


def neighbour_mean(scores, nbrs):
    out = np.full(len(scores), np.nan)
    for i, ns in enumerate(nbrs):
        if ns:
            out[i] = np.mean(scores[ns])
    return out


def perm_pvalue(recv, other, n=N_PERM):
    obs = spearmanr(recv, other, nan_policy="omit").correlation
    cnt = 0
    valid = ~np.isnan(other)
    r, o = recv[valid], other[valid]
    for _ in range(n):
        p = RNG.permutation(o)
        if spearmanr(r, p).correlation >= obs:
            cnt += 1
    return obs, (cnt + 1) / (n + 1)


def _rank(x):
    return pd.Series(x).rank().values


def partial_corr(a, b, c):
    """Partial Spearman corr(a, b | c): correlation of a and b after removing c,
    on ranks. Isolates association between a and b not explained by c."""
    ra, rb, rc = _rank(a), _rank(b), _rank(c)
    rc1 = np.c_[np.ones_like(rc), rc]
    # residualise ra and rb on rc by least squares
    ba, *_ = np.linalg.lstsq(rc1, ra, rcond=None)
    bb, *_ = np.linalg.lstsq(rc1, rb, rcond=None)
    resa, resb = ra - rc1 @ ba, rb - rc1 @ bb
    if resa.std() == 0 or resb.std() == 0:
        return np.nan
    return float(np.corrcoef(resa, resb)[0, 1])


def adjacency_specific(recv, send_same, nbrs, n=1000):
    """Does sender in a spot's NEIGHBOURS predict receiver BEYOND same-spot sender?
    Observed partial corr(receiver, neighbour-sender | same-spot sender), tested
    against a POSITION-permutation null (shuffle spots over the fixed neighbour
    graph, carrying each spot's own vector). Positive & significant => true spatial
    adjacency signal separate from co-expression."""
    send_nbr = neighbour_mean(send_same, nbrs)
    valid = ~np.isnan(send_nbr)
    obs = partial_corr(recv[valid], send_nbr[valid], send_same[valid])
    cnt = 0
    idx = np.arange(len(recv))
    for _ in range(n):
        perm = RNG.permutation(idx)
        recv_p, same_p = recv[perm], send_same[perm]
        nbr_p = neighbour_mean(same_p, nbrs)
        v = ~np.isnan(nbr_p)
        pc = partial_corr(recv_p[v], nbr_p[v], same_p[v])
        if not np.isnan(pc) and pc >= obs:
            cnt += 1
    return obs, (cnt + 1) / (n + 1)


def main():
    rows = []
    for sample, group in SAMPLES.items():
        if not os.path.isdir(os.path.join(EXT, sample)):
            print(f"[skip] {sample}: not extracted")
            continue
        M, genes, barcodes, tp = load_sample(sample)
        # align tissue positions to matrix barcodes
        tp = tp.reindex(barcodes)
        in_tissue = tp["in_tissue"].fillna(0).astype(int).values == 1 \
            if "in_tissue" in tp else np.ones(len(barcodes), bool)
        Mn = normalize(M)

        recv, recv_g = score(Mn, genes, RECEIVER)
        send, send_g = score(Mn, genes, SENDER)
        macro, _ = score(Mn, genes, MACRO)
        nbrs = hex_neighbors(tp)

        # (A) co-occurrence
        rho_co, p_co = perm_pvalue(recv, send)
        # (B) adjacency-specific: neighbour-sender predicts receiver BEYOND same-spot
        rho_adj, p_adj = adjacency_specific(recv, send, nbrs)
        # contrast: receiver vs profibrotic macrophage (co-occurrence)
        rho_macro, p_macro = perm_pvalue(recv, macro)
        # abundance-matched control: receiver vs each control-sender co-occurrence
        ctrls = abundance_matched_control(Mn, genes, send_g)
        ctrl_rhos = [spearmanr(recv, c).correlation for c in ctrls]
        ctrl_mean = float(np.mean(ctrl_rhos)); ctrl_sd = float(np.std(ctrl_rhos))
        # specificity: how far observed co-occurrence sits above the control dist
        z_vs_ctrl = (rho_co - ctrl_mean) / (ctrl_sd if ctrl_sd > 0 else np.nan)

        rows.append(dict(sample=sample, group=group, n_spots=int(len(recv)),
                         recv_genes=len(recv_g), send_genes=len(send_g),
                         rho_cooccur=round(float(rho_co), 3), p_cooccur=round(p_co, 4),
                         rho_adjacency=round(float(rho_adj), 3), p_adjacency=round(p_adj, 4),
                         rho_vs_macro=round(float(rho_macro), 3),
                         ctrl_rho_mean=round(ctrl_mean, 3), ctrl_rho_sd=round(ctrl_sd, 3),
                         z_vs_control=round(float(z_vs_ctrl), 2)))
        print(f"[{group:6s}] {sample:10s} n={len(recv):5d}  "
              f"co rho={rho_co:+.3f}(p={p_co:.3f})  "
              f"ADJ(partial) rho={rho_adj:+.3f}(p={p_adj:.3f})  "
              f"ctrl={ctrl_mean:+.3f}±{ctrl_sd:.3f}  z={z_vs_ctrl:+.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "colocalization.csv"), index=False)
    with open(os.path.join(OUT, "colocalization.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("\nwrote results/wp2_spatial/colocalization.{csv,json}")
    return df


if __name__ == "__main__":
    main()
