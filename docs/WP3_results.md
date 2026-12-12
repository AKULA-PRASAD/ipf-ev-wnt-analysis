# WP3 results — evidence-graded cell–cell communication map (IPF alveolar niche)

*Evidence-graded ligand-receptor map for the IPF alveolar niche. Consensus LR inference (LIANA `rank_aggregate`, 4,620-pair
resource) on the two WP1-validated cohorts; code `analysis/wp3_*`; outputs
`results/wp3/`. Success bar: A-grade edges must replicate across both cohorts and
beat an abundance-matched null.*

---

## Headline

The replicated, abundance-robust communication signal of the IPF alveolar niche
**converges onto the aberrant basaloid state**. It is the dominant *receiver*
among the niche nodes, fed chiefly by myofibroblasts, fibroblasts and AT1, via an
**ECM–integrin / matrix signalling axis**. The map independently recovers known
IPF molecules (MMP7, MDK, tenascin-C, fibrillar and basement-membrane collagens,
laminins) de novo.

Honest reading of scale: of 5,836 candidate edges, **1,163 are A-grade** (629
IPF-rewired), 8 B, 4,665 C. The A-set is *large because it is largely one axis in
many combinations* — collagens × integrins are combinatorially many — not 1,163
independent messages. And it is **matrix/contact signalling, which the method
cannot confirm is even diffusible**, let alone EV-vs-soluble (the ceiling).

---

## Grades (trust, not magnitude)

| grade | meaning | n |
|---|---|---|
| **A** | significant in IPF in **both** cohorts **and** beats the abundance-matched specificity null in both | 1,163 |
| **B** | replicates in both cohorts, null mixed | 8 |
| **C** | significant in IPF in one cohort only | 4,665 |

Significance = consensus `specificity_rank` ≤ 0.05 **and** permutation
`cellphone_pvals` ≤ 0.05. The abundance-matched null (our anti-confound control)
compares each edge's cell-type specificity to random gene pairs matched on the
ligand's and receptor's total-abundance deciles. That two-thirds of candidate
edges fall to **C** (one cohort only) shows the cross-cohort filter does real
work — most single-cohort "signals" do not reproduce.

## Where the replicated signal concentrates

A/B edges per sender → receiver (`results/figures/wp3_communication_map.png`):
the **aberrant basaloid column dominates** — Myofibroblast→aberrant (80),
Fibroblast→aberrant (68), AT1→aberrant (59), aberrant→aberrant (48). Myofibroblast
and fibroblast are the dominant senders overall. The niche's replicated
communication is a fibrotic mesenchyme → aberrant-epithelium (and →endothelium)
flow.

Top A-grade ligands are the fibrotic matrix program: COL1A1/COL1A2, COL4A3/4,
COL6A1/2/3, LAMA3/LAMC2/LAMB3, TNC — plus **MMP7** (a canonical IPF serum
biomarker) and **MDK** (midkine). Recovering these de novo, replicated across two
cohorts, is strong face validity. Example A-grade IPF-rewired edges:
AT1→aberrant COL4A3–SDC1, TIMP3–MET, VEGFA–integrins; myofibroblast autocrine
collagen–ITGA11/ITGB1 loops.

## What WP3 establishes — and the ceiling

**Establishes (trustworthy):**
- A reproducible, graded map in which the aberrant basaloid state is the
  communication hub of the fibrotic niche, driven by mesenchymal ECM–integrin
  signalling, recovering known IPF mediators.
- A grading that *earns* trust: cross-cohort replication + abundance null;
  single-cohort edges are demoted to C, not reported as findings.

**The ceiling (honoured) — why this cannot name the vesicle channel:**
- **Mode unresolved.** LR inference cannot separate EV, soluble and contact
  transport (confirmed in the WP3 research). Every edge is tagged accordingly;
  no edge is labelled EV-mediated.
- Moreover the dominant A-grade edges are **matrix/contact ligands** (collagens,
  laminins, integrins) — inherently matrix-bound, not diffusible — so this map
  says *nothing* about the EV vs soluble question. That question is exactly what
  the identifiability proof showed public data cannot answer, and what the Phase-2
  wet-lab shopping list is built to resolve. WP3 maps the *potential wiring*; it
  does not and cannot assign transport mode.

**Honest limits:**
- **No spatial proximity** (Mayr Visium not public): "communication" = cognate
  partners co-expressed in cell types that *could* be neighbours; adjacency is
  assumed, not measured. Biggest caveat.
- **Combinatorial inflation:** the 1,163 A-count overstates distinct biology; it
  is largely one ECM–integrin axis in many pairings.
- LR inference is not causal; resource-incomplete; the aberrant basaloid's
  receiver-dominance may partly reflect a stressed cell expressing many receptors
  (though edges passed the specificity null).
- Nodes subsampled to ≤1,500 cells/condition; end-stage explant bias;
  alveolar-macrophage node weaker (WP1 showed its composition did not replicate).

## Reproduce

```bash
python analysis/wp3_run_liana.py      # consensus LR, both cohorts x IPF/Control
python analysis/wp3_grade_edges.py    # grade A-D, abundance null, figure
```

Outputs: `results/wp3/graded_edges.csv`,
`results/wp3/graded_edges_disease_states.csv`,
`results/figures/wp3_communication_map.png`.

### Sources
- Dimitrov et al. 2022, *Nat Commun* 13:3224 (LIANA).
- Data: Habermann GSE135893; Adams GSE136831.
