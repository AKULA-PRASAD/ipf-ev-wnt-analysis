"""
P2-WP2: triage the WP3 A-grade edges by plausible TRANSPORT MECHANISM, to decide
which edge (if any) is a legitimate target for the Phase-2 EV experiment.

The Phase-2 identifiability experiment distinguishes vesicle-mediated from
soluble/surface signalling. It is only meaningful for a ligand whose transport
mode (EV vs soluble) is genuinely ambiguous. Matrix-deposited ligands (collagens,
laminins, TNC, FN1) and extracellular enzymes (MMPs) are not EV-cytosolic-delivery
candidates; secreted growth factors / morphogens are where EV-vs-soluble is a live
question (research: Wnts are the textbook multi-mode case; TGF-beta, MDK, WNT5A have
IPF-EV literature).

This script classifies every A-grade ligand, quantifies the mechanism composition
(showing the matrix dominance), and ranks the secreted-diffusible candidates by
replication strength + aberrant-basaloid involvement.

Input : results/wp3/graded_edges.csv
Output: results/p2_design/wp2_edge_triage.csv, results/p2_design/wp2_edge_triage.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---- mechanism classifier (curated; prefix rules + explicit sets) -----------
MATRIX_PREFIX = ("COL", "LAM")
MATRIX_SET = {"FN1", "TNC", "THBS1", "THBS2", "THBS3", "THBS4", "VTN", "VWF", "ELN",
              "FBN1", "FBN2", "NID1", "NID2", "HSPG2", "AGRN", "SPARC", "POSTN",
              "DCN", "LUM", "BGN", "FBLN1", "FBLN2", "FBLN5", "MFAP2", "MFAP5",
              "EFEMP1", "EFEMP2", "LTBP1", "LTBP2", "COMP", "MGP", "SPP1"}
ENZYME_PREFIX = ("MMP", "ADAM", "PLA2G", "CTS", "TIMP")
ENZYME_SET = {"PLAU", "PLAT", "LOX", "LOXL1", "LOXL2", "PLG", "F2", "ELANE"}
# secreted growth factors / morphogens / cytokines -> EV-vs-soluble is a live question
GF_PREFIX = ("WNT", "FGF", "PDGF", "TGFB", "BMP", "GDF", "IGF", "VEGF", "ANGPT",
             "CXCL", "CCL", "IL", "TNFSF", "SEMA3", "DKK", "SFRP", "WIF")
GF_SET = {"MDK", "PTN", "HGF", "EGF", "HBEGF", "AREG", "EREG", "BTC", "NRG1",
          "GRN", "ADM", "NPPC", "EDN1", "APLN", "SHH", "IHH", "DHH", "GAS6",
          "PROS1", "ANGPTL4", "ANGPTL2", "CTGF", "CCN2", "CYR61", "INHBA", "NAMPT"}
MEMBRANE_PREFIX = ("EFN", "DLL", "JAG", "NOTCH", "CDH", "EPH", "NECTIN", "PCDH")
MEMBRANE_SET = {"NCAM1", "PECAM1", "ICAM1", "VCAM1", "CD40LG", "TNFSF10"}
LIPID_SET = {"APOE", "APOA1", "APOB", "APOA2", "APOC1", "APOD"}


def classify(ligand: str) -> str:
    g = ligand.upper()
    if g in LIPID_SET:
        return "lipid_carrier"
    if g.startswith(MATRIX_PREFIX) or g in MATRIX_SET:
        return "matrix"
    if g.startswith(ENZYME_PREFIX) or g in ENZYME_SET:
        return "enzyme_protease"
    if g.startswith(MEMBRANE_PREFIX) or g in MEMBRANE_SET:
        return "membrane_contact"
    if g.startswith(GF_PREFIX) or g in GF_SET:
        return "secreted_diffusible"   # EV-vs-soluble is a LIVE question here
    return "other"


# ligands with specific IPF / EV-transport literature (annotation only, not scored)
EV_LIT = {
    "WNT5A": "IPF fibroblast EV-WNT5A, functional (Konigshoff 2018) - but C-grade here",
    "WNT3A": "Wnt multi-mode transport: EV vs lipoprotein vs cytoneme (Gross 2012; Neumann 2009)",
    "TGFB1": "latent TGF-beta documented on EV surface; master fibrosis cytokine",
    "MDK": "secreted heparin-binding GF; pro-fibrotic in mouse (causal), serum-elevated in a small IPF study (not validated); some EV reports",
    "SPP1": "osteopontin; EV-associated reported; IPF macrophage program",
    "HGF": "soluble GF via MET; EV association reported",
}


def main():
    df = pd.read_csv(os.path.join(ROOT, "results", "wp3", "graded_edges.csv"))
    df["class"] = df["ligand"].map(classify)
    A = df[df.grade == "A"].copy()

    # (1) mechanism composition of the A-grade map
    comp = A.groupby("class").agg(
        n_edges=("ligand", "size"),
        n_ligands=("ligand", "nunique"),
        n_ipf_rewired=("IPF_rewired", "sum"),
    ).sort_values("n_edges", ascending=False)
    comp["pct_edges"] = (100 * comp["n_edges"] / len(A)).round(1)

    # (2) candidate EV-vs-soluble edges = secreted_diffusible class, ranked per ligand
    sd = A[A["class"] == "secreted_diffusible"].copy()
    sd["aberrant_receiver"] = sd.target.str.contains("aberrant", case=False)
    sd["aberrant_sender"] = sd.source.str.contains("aberrant", case=False)
    rank = sd.groupby("ligand").agg(
        n_A_edges=("receptor", "size"),
        n_ipf_rewired=("IPF_rewired", "sum"),
        aberrant_receiver=("aberrant_receiver", "sum"),
        aberrant_sender=("aberrant_sender", "sum"),
        receptors=("receptor", lambda s: ",".join(sorted(set(s))[:5])),
    ).reset_index()
    rank["ev_literature"] = rank.ligand.map(EV_LIT).fillna("")
    # ranking score: replication (edges) + IPF rewiring + aberrant hub involvement
    rank["score"] = (rank.n_A_edges + rank.n_ipf_rewired
                     + rank.aberrant_receiver + rank.aberrant_sender)
    rank = rank.sort_values(["score", "n_A_edges"], ascending=False)

    os.makedirs(os.path.join(ROOT, "results", "p2_design"), exist_ok=True)
    out = rank.copy()
    out.to_csv(os.path.join(ROOT, "results", "p2_design", "wp2_edge_triage.csv"), index=False)

    # ---- figure -------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))

    classes = comp.index.tolist()
    colors = {"matrix": "#8c6d31", "secreted_diffusible": "#2a7f62",
              "enzyme_protease": "#b5651d", "membrane_contact": "#6a51a3",
              "lipid_carrier": "#999999", "other": "#cccccc"}
    ax[0].barh(classes[::-1], comp["n_edges"].values[::-1],
               color=[colors.get(c, "#ccc") for c in classes[::-1]])
    for i, c in enumerate(classes[::-1]):
        ax[0].text(comp["n_edges"][c] + 5, i, f"{comp['pct_edges'][c]:.0f}%",
                   va="center", fontsize=9)
    ax[0].set_xlabel("A-grade edges")
    ax[0].set_title("A-grade map is dominated by MATRIX\n(EV-vs-soluble only a live "
                    "question for 'secreted_diffusible')")

    top = rank.head(10).iloc[::-1]
    ybars = np.arange(len(top))
    ax[1].barh(ybars, top.n_A_edges, color="#2a7f62", label="A-grade edges")
    ax[1].barh(ybars, top.n_ipf_rewired, color="#1b4f3f", height=0.5,
               label="IPF-rewired")
    ax[1].set_yticks(ybars)
    ax[1].set_yticklabels(top.ligand)
    ax[1].set_xlabel("edge count")
    ax[1].set_title("Top replicated secreted-diffusible candidates\n(EV-vs-soluble "
                    "experiment targets)")
    ax[1].legend(fontsize=9)

    fig.suptitle("P2-WP2 edge triage: which replicated edge is a legitimate EV experiment target?",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    figpath = os.path.join(ROOT, "results", "p2_design", "wp2_edge_triage.png")
    fig.savefig(figpath, dpi=150, bbox_inches="tight")

    # ---- console ------------------------------------------------------------
    print("=== A-grade mechanism composition ===")
    print(comp.to_string())
    print("\n=== top secreted-diffusible EV-vs-soluble candidates ===")
    cols = ["ligand", "n_A_edges", "n_ipf_rewired", "aberrant_receiver",
            "aberrant_sender", "score", "receptors", "ev_literature"]
    print(rank[cols].head(10).to_string(index=False))
    print(f"\nwrote {figpath}")
    print(f"wrote results/p2_design/wp2_edge_triage.csv")


if __name__ == "__main__":
    main()
