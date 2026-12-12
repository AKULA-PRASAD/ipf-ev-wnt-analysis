"""
WP3 step 2 — grade communication edges A-D and write the map.

Trust, not magnitude. An edge is a (source, target, ligand_complex,
receptor_complex) tuple.

Significance (per cohort, IPF): consensus specificity_rank <= 0.05 AND
permutation cellphone_pvals <= 0.05.

Grades:
  A  significant in IPF in BOTH cohorts  AND  passes the expression-matched
     specificity null in BOTH cohorts (localization beats abundance-matched
     random gene pairs)
  B  significant in IPF in BOTH cohorts  but null mixed/failed (replicates, but
     specificity partly abundance-explained)
  C  significant in IPF in ONE cohort only
  (D = everything else; not enumerated)

Every edge carries: mode = "unresolved (EV / soluble / contact)" — inference
cannot attribute transport (the ceiling). IPF_rewired = significant in IPF but
not in Control.

The expression-matched specificity null is our anti-abundance control: using the
per-node mean-expression tables, an edge's NATMI-style specificity
  spec = (meanL_in_source / sum_nodes meanL) * (meanR_in_target / sum_nodes meanR)
is compared to the specificity of random gene pairs matched to the ligand's and
receptor's total-abundance deciles. p<=0.05 => specific beyond abundance.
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
OUT = os.path.join(ROOT, "results", "wp3")

SPEC_RANK = 0.05
CPDB_P = 0.05
NULL_N = 300
NULL_P = 0.05
KEY = ["source", "target", "ligand_complex", "receptor_complex"]
rng = np.random.default_rng(0)


def load(cohort, cond):
    return pd.read_csv(os.path.join(OUT, f"liana_{cohort}_{cond}.csv"))


def sig_set(df):
    s = df[(df.specificity_rank <= SPEC_RANK) & (df.cellphone_pvals <= CPDB_P)]
    return s


def mean_expr(cohort, cond):
    me = pd.read_csv(os.path.join(OUT, f"meanexpr_{cohort}_{cond}.csv.gz"), index_col=0)
    me.index = me.index.astype(str)
    return me


def gene_total_decile(me):
    tot = me.sum(axis=1)
    tot = tot[tot > 0]
    dec = pd.qcut(tot.rank(method="first"), 10, labels=False)
    pool = {d: tot.index[dec.values == d].to_numpy() for d in range(10)}
    return tot, dec, pool


def spec_of(me, gene, node, tot):
    if gene not in me.index or node not in me.columns:
        return None
    denom = tot.get(gene, 0.0)
    if denom <= 0:
        return None
    return me.at[gene, node] / denom


def matched_null_p(me, tot, dec, pool, L, src, R, tgt):
    """p = P(random abundance-matched pair has specificity >= observed)."""
    sL = spec_of(me, L, src, tot)
    sR = spec_of(me, R, tgt, tot)
    if sL is None or sR is None:
        return np.nan
    obs = sL * sR
    if L not in dec.index or R not in dec.index:
        return np.nan
    poolL = pool[int(dec[L])]
    poolR = pool[int(dec[R])]
    if len(poolL) < 5 or len(poolR) < 5:
        return np.nan
    Ls = rng.choice(poolL, NULL_N)
    Rs = rng.choice(poolR, NULL_N)
    specL = (me.loc[Ls, src].to_numpy() / tot.loc[Ls].to_numpy())
    specR = (me.loc[Rs, tgt].to_numpy() / tot.loc[Rs].to_numpy())
    null = specL * specR
    return float((1 + np.sum(null >= obs)) / (1 + len(null)))


def main():
    cohorts = ["Habermann", "Adams"]
    sig = {(c, cond): sig_set(load(c, cond)) for c in cohorts for cond in ["IPF", "Control"]}
    sig_keys = {k: set(map(tuple, v[KEY].values)) for k, v in sig.items()}

    # candidate IPF edges = union of IPF-significant across cohorts
    ipf_union = pd.concat([sig[("Habermann", "IPF")], sig[("Adams", "IPF")]])[KEY].drop_duplicates()

    # expression-matched null setup per cohort (IPF)
    null_ctx = {}
    for c in cohorts:
        me = mean_expr(c, "IPF")
        tot, dec, pool = gene_total_decile(me)
        null_ctx[c] = (me, tot, dec, pool)

    rows = []
    for _, e in ipf_union.iterrows():
        k = tuple(e[KEY].values)
        src, tgt, lc, rc = k
        in_hab = k in sig_keys[("Habermann", "IPF")]
        in_ada = k in sig_keys[("Adams", "IPF")]
        rewired = (k not in sig_keys[("Habermann", "Control")]) and \
                  (k not in sig_keys[("Adams", "Control")])
        # ligand/receptor representative genes for null (single-gene lookups)
        # pull from Habermann IPF table row if present else Adams
        src_row = sig[("Habermann", "IPF")] if in_hab else sig[("Adams", "IPF")]
        r = src_row[(src_row.source == src) & (src_row.target == tgt) &
                    (src_row.ligand_complex == lc) & (src_row.receptor_complex == rc)].iloc[0]
        L, R = str(r["ligand"]), str(r["receptor"])
        # null in each cohort where significant
        pvals = {}
        for c in cohorts:
            me, tot, dec, pool = null_ctx[c]
            pvals[c] = matched_null_p(me, tot, dec, pool, L, src, R, tgt)
        passes = [c for c in cohorts if not np.isnan(pvals[c]) and pvals[c] <= NULL_P]

        if in_hab and in_ada:
            grade = "A" if len(passes) == 2 else "B"
        else:
            grade = "C"
        rows.append({
            "source": src, "target": tgt, "ligand": lc, "receptor": rc,
            "sig_Habermann_IPF": in_hab, "sig_Adams_IPF": in_ada,
            "IPF_rewired": rewired,
            "null_p_Habermann": round(pvals["Habermann"], 4) if not np.isnan(pvals["Habermann"]) else None,
            "null_p_Adams": round(pvals["Adams"], 4) if not np.isnan(pvals["Adams"]) else None,
            "grade": grade,
            "mode": "unresolved (EV / soluble / contact)",
        })
    edges = pd.DataFrame(rows).sort_values(["grade", "source", "target"])
    edges.to_csv(os.path.join(OUT, "graded_edges.csv"), index=False)

    # summary
    summ = edges.grade.value_counts().reindex(["A", "B", "C"]).fillna(0).astype(int)
    rewired_A = edges[(edges.grade == "A") & (edges.IPF_rewired)]
    print("=== WP3 edge grades ===")
    print(summ.to_string())
    print(f"\nA-grade edges: {int(summ.get('A',0))}  (IPF-rewired A: {len(rewired_A)})")
    print("\nAll A-grade edges:")
    cols = ["source", "target", "ligand", "receptor", "IPF_rewired",
            "null_p_Habermann", "null_p_Adams"]
    print(edges[edges.grade == "A"][cols].to_string(index=False))

    # edges touching the WP1-validated disease states
    focus = edges[(edges.grade.isin(["A", "B"])) &
                  (edges.source.isin(["AT2_aberrant", "Myofibroblast"]) |
                   edges.target.isin(["AT2_aberrant", "Myofibroblast"]))]
    focus.to_csv(os.path.join(OUT, "graded_edges_disease_states.csv"), index=False)
    print(f"\nA/B edges touching aberrant-basaloid or myofibroblast: {len(focus)}")
    print(focus[["grade", "source", "target", "ligand", "receptor", "IPF_rewired"]].head(25).to_string(index=False))

    make_figure(edges, summ)


def make_figure(edges, summ):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    # panel A: grade counts
    colors = {"A": "#1a7f37", "B": "#b58900", "C": "#b0b0b0"}
    ax[0].bar(summ.index, summ.values, color=[colors[g] for g in summ.index])
    for i, (g, v) in enumerate(summ.items()):
        ax[0].text(i, v + 0.5, str(v), ha="center", fontweight="bold")
    ax[0].set_title("Communication edges by evidence grade\n"
                    "(A = replicates in both cohorts + beats abundance null)")
    ax[0].set_ylabel("number of edges")
    ax[0].set_xlabel("grade")

    # panel B: A/B edges touching disease states, as a source->target heatmap count
    ab = edges[edges.grade.isin(["A", "B"])]
    nodes = ["AT2", "AT2_aberrant", "AT1", "Myofibroblast", "Fibroblast",
             "Macrophage", "Endothelial"]
    mat = np.zeros((len(nodes), len(nodes)))
    for _, e in ab.iterrows():
        if e.source in nodes and e.target in nodes:
            mat[nodes.index(e.source), nodes.index(e.target)] += 1
    im = ax[1].imshow(mat, cmap="PuBuGn")
    ax[1].set_xticks(range(len(nodes))); ax[1].set_xticklabels(nodes, rotation=45, ha="right", fontsize=8)
    ax[1].set_yticks(range(len(nodes))); ax[1].set_yticklabels(nodes, fontsize=8)
    ax[1].set_xlabel("receiver (target)"); ax[1].set_ylabel("sender (source)")
    ax[1].set_title("A/B edges per sender→receiver\n(replicated niche communication)")
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if mat[i, j] > 0:
                ax[1].text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=8,
                           color="white" if mat[i, j] > mat.max()*0.6 else "black")
    fig.colorbar(im, ax=ax[1], fraction=0.046, label="# edges")
    fig.suptitle("WP3: evidence-graded cell–cell communication map, IPF alveolar niche "
                 "(mode EV/soluble/contact unresolved)", fontsize=12, y=1.01)
    fig.tight_layout()
    p = os.path.join(ROOT, "results", "figures", "wp3_communication_map.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
