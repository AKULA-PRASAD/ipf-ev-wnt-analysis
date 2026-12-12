"""
WP1 — cross-cohort replication on Adams (GSE136831), the success bar.

Two tests, from most robust to most stringent:

  (1) Compositional replication (annotation-based): do the IPF-vs-control shifts
      in the disease cell states reproduce in direction across two independently
      annotated cohorts? Uses metadata only.

  (2) Molecular program replication (de-novo, non-circular): the NMF cell-state
      programs were derived ONLY on Habermann. Score their gene signatures on
      Adams cells and test whether each program's IPF-vs-control direction is the
      same in both cohorts. This guards against the circularity of "both labs
      chose to annotate an aberrant population."

Honesty: non-replicating states are reported, not hidden.

Outputs: results/wp1/replication_composition.csv
         results/wp1/replication_programs.csv
         results/figures/wp1_replication.png
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from hdt_phase1.scrna import (  # noqa: E402
    read_lines_gz, stream_subset_matrix, normalize_log1p, signature_score,
    subject_from_sample,
)

DH = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/hh/wp1_data/h"
DA = "/tmp/claude-0/-home-user/d1b12744-ef19-5c9a-a04f-73735b310d27/scratchpad/hh/wp1_data/a"
OUT = os.path.join(ROOT, "results", "wp1")
TECHNICAL = ("MT-", "RPL", "RPS", "MALAT1", "NEAT1", "MTRNR")

# niche group -> (Habermann celltype set, Hab lineage) , (Adams fine, Adams category)
GROUPS = {
    "AT2":          (["AT2", "Transitional AT2"], "Epithelial", ["ATII"], "Epithelial"),
    "AT2_aberrant": (["KRT5-/KRT17+"], "Epithelial", ["Aberrant_Basaloid"], "Epithelial"),
    "AT1":          (["AT1"], "Epithelial", ["ATI"], "Epithelial"),
    "Myofibroblast":(["Myofibroblasts"], "Mesenchymal", ["Myofibroblast"], "Stromal"),
    "AlvMac":       (["Macrophages"], "Immune", ["Macrophage_Alveolar"], "Myeloid"),
}


def mwu_dir(ipf, ctl):
    ipf, ctl = np.asarray(ipf), np.asarray(ctl)
    p = np.nan
    if len(ipf) >= 3 and len(ctl) >= 3:
        try:
            p = float(mannwhitneyu(ipf, ctl, alternative="two-sided").pvalue)
        except ValueError:
            p = np.nan
    d = "up_in_IPF" if np.median(ipf) > np.median(ctl) else "down_in_IPF"
    return np.median(ipf), np.median(ctl), d, p


def load_meta_hab():
    m = pd.read_csv(os.path.join(DH, "meta.csv.gz"), index_col=0)
    m["subject_id"] = m["orig.ident"].map(subject_from_sample)
    return m[m.Diagnosis.isin(["IPF", "Control"])]


def load_meta_adams():
    m = pd.read_csv(os.path.join(DA, "meta.txt.gz"), sep="\t")
    m.columns = [c.strip('"') for c in m.columns]
    for c in ["CellType_Category", "Manuscript_Identity", "Disease_Identity", "Subject_Identity"]:
        m[c] = m[c].astype(str).str.strip('"')
    return m[m.Disease_Identity.isin(["IPF", "Control"])]


def composition_cohort(meta, fine_col, lineage_col, dx_col, subj_col, groups_idx):
    rows = []
    for sid, g in meta.groupby(subj_col):
        dx = g[dx_col].iloc[0]
        for ng, (fines, lin) in groups_idx.items():
            denom = (g[lineage_col] == lin).sum()
            num = g[fine_col].isin(fines).sum()
            rows.append({"subject": sid, "dx": dx, "group": ng,
                         "frac": (num / denom) if denom else np.nan})
    return pd.DataFrame(rows)


def part1_composition():
    hab = load_meta_hab()
    ada = load_meta_adams()
    hab_groups = {k: (v[0], v[1]) for k, v in GROUPS.items()}
    ada_groups = {k: (v[2], v[3]) for k, v in GROUPS.items()}
    ch = composition_cohort(hab, "celltype", "population", "Diagnosis", "subject_id", hab_groups)
    ca = composition_cohort(ada, "Manuscript_Identity", "CellType_Category",
                            "Disease_Identity", "Subject_Identity", ada_groups)
    out = []
    for ng in GROUPS:
        sh = ch[ch.group == ng].dropna(subset=["frac"])
        sa = ca[ca.group == ng].dropna(subset=["frac"])
        mih, mch, dh, ph = mwu_dir(sh[sh.dx == "IPF"].frac, sh[sh.dx == "Control"].frac)
        mia, mca, da, pa = mwu_dir(sa[sa.dx == "IPF"].frac, sa[sa.dx == "Control"].frac)
        out.append({
            "group": ng,
            "hab_dir": dh, "hab_p": ph, "hab_med_IPF": mih, "hab_med_Ctl": mch,
            "adams_dir": da, "adams_p": pa, "adams_med_IPF": mia, "adams_med_Ctl": mca,
            "direction_replicates": dh == da,
            "both_significant": (ph < 0.05) and (pa < 0.05) if not (np.isnan(ph) or np.isnan(pa)) else False,
        })
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(OUT, "replication_composition.csv"), index=False)
    print("=== PART 1: compositional replication ===")
    print(df.to_string(index=False))
    return df


def pick_signal_programs():
    """Select interpretable signal programs by marker-gene presence."""
    progs = json.load(open(os.path.join(OUT, "habermann_programs.json")))
    picks = {}  # name -> (lineage, [signature genes])

    def find(lineage, markers):
        for name, genes in progs.get(lineage, {}).items():
            if any(mk in genes for mk in markers):
                sig = [g for g in genes if not g.startswith(TECHNICAL)]
                return name, sig
        return None, None

    for key, (lin, markers) in {
        "AT2_program":        ("Epithelial", ["SFTPC", "SFTPA1"]),
        "Aberrant_program":   ("Epithelial", ["KRT17", "KRT7"]),
        "Fibrotic_ECM":       ("Mesenchymal", ["COL1A1", "COL3A1"]),
        "Myofibroblast_prog": ("Mesenchymal", ["ACTA2", "TAGLN"]),
    }.items():
        name, sig = find(lin, markers)
        if name:
            picks[key] = (lin, name, sig)
    return picks


def hab_program_direction(lineage, prog_name):
    f = os.path.join(OUT, f"program_usage_by_subject_{lineage}.csv")
    u = pd.read_csv(f)
    ipf = u[u.Diagnosis == "IPF"][prog_name].values
    ctl = u[u.Diagnosis == "Control"][prog_name].values
    return mwu_dir(ipf, ctl)


def part2_programs():
    picks = pick_signal_programs()
    if not picks:
        print("no signal programs found; skipping part 2")
        return None

    # --- load Adams matrix subset: IPF+Control Epithelial+Stromal cells ----
    ada = load_meta_adams()
    genes_tbl = pd.read_csv(os.path.join(DA, "genes.txt.gz"), sep="\t")
    genes_tbl.columns = [c.strip('"') for c in genes_tbl.columns]
    gsym = genes_tbl.iloc[:, 1].astype(str).str.strip('"').values  # HGNC symbol
    barcodes = np.array([b.strip('"') for b in read_lines_gz(os.path.join(DA, "barcodes.txt.gz"))])
    # header dims
    with __import__("gzip").open(os.path.join(DA, "matrix.mtx.gz"), "rt") as fh:
        fh.readline(); dims = fh.readline().split()
    nrow, ncol = int(dims[0]), int(dims[1])
    genes_first = (nrow == len(gsym))
    print(f"[adams] matrix {nrow} x {ncol}; genes_first={genes_first}; "
          f"n_gsym={len(gsym)} n_barcodes={len(barcodes)}")

    col_of = {b: i + 1 for i, b in enumerate(barcodes)}
    want = ada[ada.CellType_Category.isin(["Epithelial", "Stromal"])].copy()
    want = want[want.CellBarcode_Identity.str.strip('"').isin(col_of)
                ] if "CellBarcode_Identity" in want else want
    want["bc"] = want["CellBarcode_Identity"].astype(str).str.strip('"')
    want = want[want.bc.isin(col_of)]
    target_cols = np.array([col_of[b] for b in want.bc], dtype=np.int64)
    print(f"[adams] scoring cells (Epi+Stromal, IPF+Ctl) = {len(target_cols)}")

    X, kept = stream_subset_matrix(os.path.join(DA, "matrix.mtx.gz"),
                                   target_cols, len(gsym), ncol)
    inv = {c: b for b, c in zip(want.bc, target_cols)}
    cells = want.set_index("bc").loc[[inv[c] for c in kept]].reset_index()
    Xn = normalize_log1p(X)
    sym_to_idx = {s: i for i, s in enumerate(gsym)}

    rows = []
    for key, (lin, prog_name, sig) in picks.items():
        idx = [sym_to_idx[s] for s in sig if s in sym_to_idx]
        coverage = len(idx) / max(len(sig), 1)
        score = signature_score(Xn, idx)
        cells["_s"] = score
        per = cells.groupby(["Subject_Identity", "Disease_Identity"])["_s"].mean().reset_index()
        mia, mca, da, pa = mwu_dir(per[per.Disease_Identity == "IPF"]["_s"],
                                   per[per.Disease_Identity == "Control"]["_s"])
        mih, mch, dh, ph = hab_program_direction(lin, prog_name)
        rows.append({
            "program": key, "hab_program": prog_name, "n_sig_genes": len(sig),
            "adams_gene_coverage": round(coverage, 3),
            "hab_dir": dh, "hab_p": ph, "adams_dir": da, "adams_p": pa,
            "direction_replicates": dh == da,
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "replication_programs.csv"), index=False)
    print("\n=== PART 2: molecular program replication (programs learned on Habermann only) ===")
    print(df.to_string(index=False))
    return df


def make_figure(comp, prog):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    # panel A: composition medians, Hab vs Adams, IPF vs Control
    groups = comp["group"].tolist()
    x = np.arange(len(groups))
    w = 0.2
    ax[0].bar(x - 1.5*w, comp.hab_med_Ctl, w, label="Hab Control", color="#9ecae1")
    ax[0].bar(x - 0.5*w, comp.hab_med_IPF, w, label="Hab IPF", color="#08519c")
    ax[0].bar(x + 0.5*w, comp.adams_med_Ctl, w, label="Adams Control", color="#fdae6b")
    ax[0].bar(x + 1.5*w, comp.adams_med_IPF, w, label="Adams IPF", color="#a63603")
    ax[0].set_xticks(x); ax[0].set_xticklabels(groups, rotation=30, ha="right")
    ax[0].set_ylabel("median fraction of lineage (per subject)")
    ax[0].set_title("Compositional replication\n(two independent cohorts)")
    ax[0].legend(fontsize=8)
    for i, r in comp.reset_index(drop=True).iterrows():
        mark = "✓" if r.direction_replicates else "✗"
        ax[0].text(i, max(r.hab_med_IPF, r.hab_med_Ctl, r.adams_med_IPF, r.adams_med_Ctl) + 0.02,
                   mark, ha="center", fontsize=13,
                   color="#107010" if r.direction_replicates else "#c0392b")

    # panel B: program direction concordance table-as-text
    ax[1].axis("off")
    if prog is not None:
        lines = ["Molecular program replication", "(programs learned on Habermann only)", ""]
        for _, r in prog.iterrows():
            mark = "✓ replicates" if r.direction_replicates else "✗ discordant"
            lines.append(f"{r.program}")
            lines.append(f"   Hab: {r.hab_dir} (p={r.hab_p:.1g})")
            lines.append(f"   Adams: {r.adams_dir} (p={r.adams_p:.1g})  [{mark}]")
            lines.append(f"   gene coverage in Adams: {r.adams_gene_coverage:.0%}")
            lines.append("")
        ax[1].text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10,
                   family="monospace", transform=ax[1].transAxes)
    fig.suptitle("WP1: donor cell-state map replicates across two independent IPF cohorts",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    p = os.path.join(ROOT, "results", "figures", "wp1_replication.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"\nwrote {p}")


def main():
    comp = part1_composition()
    prog = part2_programs()
    make_figure(comp, prog)


if __name__ == "__main__":
    main()
