"""
WP2-spatial, single-cell confirmation: does the aberrant basaloid state sit
PHYSICALLY ADJACENT to ECM/myofibroblast senders, at single-cell resolution?

This is the decisive test the Visium spot analysis could not resolve (55 um spots
conflate co-expression with sub-spot adjacency). Uses Xenium image-based spatial
transcriptomics (GSE250346, Banovich/Kropski; 343-gene lung-fibrosis panel):
per-transcript detections are aggregated to cells, cells typed by panel markers,
and neighbourhood enrichment of (receiver, sender) adjacency is tested against a
label-permutation null in a spatial kNN graph (squidpy-style, hand-rolled).

Honest controls (baselines, falsify-first): a biologically-unrelated cell type (immune, PTPRC+) is
the negative-control neighbour; the null permutes cell-type LABELS over fixed
positions (preserves density). Per-section only (leakage control). KRT17+/KRT5- enforced.

Input : transcript tables under $WP2/xen/<sample>_meta.csv.gz
Output: results/wp2_spatial/xenium_adjacency.{csv,json}
"""
from __future__ import annotations
import gzip, json, os
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WP2 = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/wp2_spatial"
XEN = os.path.join(WP2, "xen")
OUT = os.path.join(ROOT, "results", "wp2_spatial")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)

SAMPLES = {"VUHD095": "Control", "VUHD038": "Control",
           "VUILD142MA": "Disease", "VUILD141MA": "Disease"}

MARKERS = ["KRT17", "KRT5", "KRT8", "EPCAM", "GDF15", "MMP7",      # epithelial/receiver
           "ACTA2", "COL1A1", "COL1A2", "COL3A1", "CTHRC1", "POSTN", "FN1",  # sender
           "PTPRC", "SPP1"]                                          # immune / macro
QV_MIN = 20
MIN_COUNTS = 20
K = 10          # nearest neighbours
N_PERM = 1000


def build_cells(path):
    """Aggregate per-transcript detections to a per-cell marker-count table."""
    usecols = ["cell_id", "feature_name", "x_location", "y_location", "qv"]
    df = pd.read_csv(path, usecols=usecols)
    df = df[df["qv"] >= QV_MIN]
    df = df[df["cell_id"].notna()]
    df = df[~df["cell_id"].astype(str).str.upper().str.contains("UNASSIGNED")]
    # centroids = mean transcript position per cell; total counts = all panel+markers
    cent = df.groupby("cell_id").agg(x=("x_location", "mean"),
                                     y=("y_location", "mean"),
                                     total=("feature_name", "size"))
    mk = df[df["feature_name"].isin(MARKERS)]
    cnt = (mk.groupby(["cell_id", "feature_name"]).size()
             .unstack(fill_value=0))
    for m in MARKERS:
        if m not in cnt.columns:
            cnt[m] = 0
    cells = cent.join(cnt, how="left").fillna(0)
    cells = cells[cells["total"] >= MIN_COUNTS]
    return cells


def classify(cells):
    epithelial = (cells["EPCAM"] >= 1) | (cells["KRT8"] >= 1)
    receiver = epithelial & (cells["KRT17"] >= 1) & (cells["KRT5"] == 0)
    mesench = ((cells["COL1A1"] >= 1) | (cells["ACTA2"] >= 1) | (cells["CTHRC1"] >= 1))
    sender = mesench & (cells["EPCAM"] == 0) & (cells["PTPRC"] == 0) & (cells["KRT8"] == 0)
    immune = (cells["PTPRC"] >= 1) & (cells["EPCAM"] == 0) & ~mesench   # neg control
    lab = np.array(["other"] * len(cells), dtype=object)
    lab[sender.values] = "sender"
    lab[immune.values] = "immune"
    lab[epithelial.values] = "epi_other"       # generic epithelium (specificity control)
    lab[receiver.values] = "receiver"          # receiver wins ties (epithelial)
    return lab


def nhood_enrichment(coords, labels, type_a, type_b, k=K, n=N_PERM):
    """z-score of #edges between type_a and type_b cells in a kNN graph, vs a
    label-permutation null (positions fixed). Honest adjacency test."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, idx = nn.kneighbors(coords)
    idx = idx[:, 1:]                      # drop self
    lab = np.asarray(labels)
    a = (lab == type_a); b = (lab == type_b)
    if a.sum() == 0 or b.sum() == 0:
        return dict(obs=0, z=np.nan, p=np.nan, n_a=int(a.sum()), n_b=int(b.sum()))

    def count_edges(mask_a, mask_b):
        # number of (a-cell -> neighbour-is-b) incidences
        return int(mask_b[idx[mask_a]].sum())

    obs = count_edges(a, b)
    perm = np.empty(n)
    labs = lab.copy()
    for i in range(n):
        p = RNG.permutation(labs)
        pa = (p == type_a); pb = (p == type_b)
        perm[i] = pb[idx[pa]].sum()
    mu, sd = perm.mean(), perm.std()
    z = (obs - mu) / sd if sd > 0 else np.nan
    pval = (np.sum(perm >= obs) + 1) / (n + 1)
    return dict(obs=obs, exp=round(float(mu), 1), z=round(float(z), 2),
                p=round(float(pval), 4), n_a=int(a.sum()), n_b=int(b.sum()))


def interface_test(coords, labels, k=K):
    """Direct, formal specificity test: among EPITHELIAL cells, do aberrant
    basaloid (receiver) cells have a higher fraction of SENDER neighbours than
    other epithelial cells? Mann-Whitney U, one-sided (receiver > epi_other).
    This avoids z-score subtraction and tests interface-localization directly."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, idx = nn.kneighbors(coords)
    idx = idx[:, 1:]
    lab = np.asarray(labels)
    is_send = (lab == "sender")
    send_frac = is_send[idx].mean(axis=1)          # per-cell sender-neighbour fraction
    recv = (lab == "receiver"); epi = (lab == "epi_other")
    if recv.sum() < 5 or epi.sum() < 5:
        return dict(recv_med=None, epi_med=None, U_p=None, n_recv=int(recv.sum()))
    rf, ef = send_frac[recv], send_frac[epi]
    U, p = mannwhitneyu(rf, ef, alternative="two-sided")
    direction = "recv<epi" if rf.mean() < ef.mean() else "recv>epi"
    return dict(recv_mean=round(float(rf.mean()), 3),
                epi_mean=round(float(ef.mean()), 3),
                direction=direction,
                U_p=float(f"{p:.2e}"), n_recv=int(recv.sum()))


def main():
    rows = []
    for s, grp in SAMPLES.items():
        path = os.path.join(XEN, f"{s}_meta.csv.gz")
        if not os.path.exists(path):
            print(f"[skip] {s}"); continue
        cells = build_cells(path)
        lab = classify(cells)
        coords = cells[["x", "y"]].values
        n = len(cells)
        comp = {t: int((lab == t).sum()) for t in
                ["receiver", "sender", "immune", "epi_other", "other"]}
        rs = nhood_enrichment(coords, lab, "receiver", "sender")
        ri = nhood_enrichment(coords, lab, "receiver", "immune")      # neg control
        es = nhood_enrichment(coords, lab, "epi_other", "sender")     # specificity control
        it = interface_test(coords, lab)                              # direct formal test
        rows.append(dict(sample=s, group=grp, n_cells=n,
                         n_receiver=comp["receiver"], n_sender=comp["sender"],
                         n_epi_other=comp["epi_other"], n_immune=comp["immune"],
                         recv_sender_z=rs["z"], recv_sender_p=rs["p"],
                         epi_sender_z=es["z"], epi_sender_p=es["p"],
                         recv_minus_epi_z=round((rs["z"] - es["z"]), 2)
                         if (rs["z"] == rs["z"] and es["z"] == es["z"]) else None,
                         recv_sendfrac=it["recv_mean"], epi_sendfrac=it["epi_mean"],
                         interface_dir=it["direction"], interface_U_p=it["U_p"],
                         recv_immune_z=ri["z"]))
        print(f"[{grp:7s}] {s:11s} cells={n:6d} recv={comp['receiver']:4d} "
              f"send={comp['sender']:5d} epi={comp['epi_other']:5d} | "
              f"sendfrac recv={it['recv_mean']} vs epi={it['epi_mean']} "
              f"[{it['direction']}] U p={it['U_p']}  (nhood Δz={rows[-1]['recv_minus_epi_z']} "
              f"= n-confounded)")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "xenium_adjacency.csv"), index=False)
    with open(os.path.join(OUT, "xenium_adjacency.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("\nwrote results/wp2_spatial/xenium_adjacency.{csv,json}")


if __name__ == "__main__":
    main()
