# P2 target-verification — scoping brief (3rd-cohort test of WNT3A → aberrant basaloid)

*Pre-registered third-cohort test of the WNT3A -> aberrant-basaloid edge. This brief fixes the method and the pass/fail
rule BEFORE the third cohort is touched, so the result cannot be tuned.*

---

## Objective

The entire Phase-2 experiment targets one edge from the WP3 communication map:
**WNT3A, sent by AT1, received by aberrant basaloid (AT2_aberrant) via FZD3/LRP6,
IPF-rewired** — graded **A** (significant in IPF in both selection cohorts + beats the
abundance-matched specificity null in both). That grade rests on **two** cohorts
(Habermann GSE135893, Adams GSE136831), which are *the* IPF Cell Atlas pair and the two
datasets in which the aberrant-basaloid state was co-defined. Before any bench work, we
ask the hardest fair question: **does the target edge survive a third, independent
cohort that had no role in defining the state?** A null here would change the Phase-2
target — which is exactly why it is worth running.

> Correction banked from reading the graded map: the WNT3A **sender is AT1**, the
> **receiver is aberrant basaloid** (receptor FZD3_LRP6). "WNT3A → aberrant basaloid"
> means signalling *to* the basaloid cell. The experiment's conditioned-medium sender
> is therefore the WNT3A-expressing AT1 compartment.

## Third cohort — Reyfman et al. 2019 (GSE122960)

- **Why it is the right independent test:** Northwestern/Misharin lab, generated
  independently of the Vanderbilt(Habermann)/Yale(Adams) atlas pair; **8 control
  ("Donor") + 4 IPF** full-lung 10x samples (other ILDs ignored). Accessible from this
  environment as per-sample CellRanger `filtered_gene_bc_matrices_h5.h5`
  (`ftp.ncbi.nlm.nih.gov`, verified).
- **Known limitation, stated up front:** the aberrant-basaloid state is **rare** here —
  Adams et al. recovered only ~80 such cells in the whole Reyfman dataset. The receiver
  node is therefore **power-limited by biology, not by our method**; no third public
  cohort matches Habermann/Adams for aberrant-basaloid depth (they are the two deepest,
  and both are already used). This limit shapes the method and the verdict below.

## Method — targeted ligand/receptor co-expression specificity (NOT permutation LIANA)

Permutation-based LIANA `rank_aggregate` (the WP3 engine) needs a well-populated
receiver node to be stable. With a self-annotated cohort and ~tens of basaloid cells,
re-running it would mostly produce abstentions. So we test the **ingredients of the
edge** with a right-powered specificity statistic instead — honest about what it can and
cannot claim.

1. **Self-annotation (non-circular).** No author labels ship with GSE122960. Assign each
   QC-passing cell to the node whose **canonical marker signature** it scores highest on,
   above a confidence margin; nodes = {AT1, AT2, aberrant_basaloid, Fibroblast,
   Myofibroblast, Macrophage, Endothelial}. Markers are canonical and fixed here (not
   tuned to the result): AT1 = AGER, PDPN, CAV1, RTKN2; AT2 = SFTPC, SFTPB, LAMP3,
   SFTPA1; aberrant_basaloid = KRT17, CDKN2A, LAMB3, LAMC2, TP63, COL1A1 **with KRT5
   low** (the KRT5−/KRT17+ definition); Fibroblast = COL1A1, PDGFRA, LUM; Myofibroblast
   = ACTA2, POSTN, CTHRC1; Macrophage = MARCO, MRC1, LYZ; Endothelial = PECAM1, VWF,
   CLDN5. Using Habermann/Adams labels would be circular; canonical markers are not.
2. **Sender test (T1, well-powered):** is **WNT3A specific to AT1** in Reyfman IPF?
   NATMI-style specificity `spec_L = mean(WNT3A | AT1) / Σ_nodes mean(WNT3A)`, plus the
   AT1 detection fraction, compared to the **abundance-matched specificity null** (WP3
   method: random genes in WNT3A's total-abundance decile).
3. **Receiver test (T2, power-limited):** are **FZD3 and LRP6 expressed on aberrant
   basaloid** in IPF (detection fraction + specificity)? Reported with the basaloid cell
   count; **ABSTAIN if < 25 basaloid cells** (calibrated abstention).
4. **IPF-rewiring test (T3):** is the pattern IPF-enriched vs control — WNT3A-in-AT1
   level/`spec` higher in IPF, and the basaloid receiver present in IPF (≈absent in
   control, as reported)?

## Pre-registered verdict rule

- **CONFIRMS** if T1 holds (WNT3A AT1-specific, beats abundance null, same direction as
  Habermann/Adams) **and** T2 shows FZD3 and/or LRP6 detectable on basaloid in IPF
  **and** T3 shows IPF-enrichment.
- **PARTIAL (sender-confirmed)** if T1 + T3 hold but T2 abstains/ambiguous from basaloid
  sparsity — the most likely outcome given the known rarity, and an honest one.
- **FAILS** if WNT3A is not AT1-specific in Reyfman, or the IPF direction reverses.
- **ABSTAIN** on any node with < 25 cells rather than report an unstable number.

## Baselines & controls

- Abundance-matched specificity null for every specificity claim (anti-abundance).
- A **positive control edge** independent of the target: at least one non-WNT A-grade
  edge from the WP3 map (e.g. an AT1→AT2_aberrant laminin/integrin edge) checked the
  same way, to show the method reproduces *known* replicated biology in Reyfman.
- A **negative control**: a ligand not expected to be AT1-specific, to show the
  specificity statistic is not trivially positive.

## Honest limits

- Self-annotation introduces our own labelling choices; mitigated by canonical markers +
  a confidence margin, but it is not the authors' annotation.
- Co-expression specificity is **not identical** to LIANA's permutation metric; we test
  the edge's *ingredients*, not re-derive its A-grade — so a "CONFIRMS" means the
  components replicate, not that an identical pipeline re-graded it A.
- One additional cohort is one test, not a meta-analysis; and transport mode
  (EV/soluble/contact) remains unresolved — this verifies the *target*, not the channel.
- This moves **no gate**. It hardens (or revises) the Phase-2 target; execution stays
  collaborator-gated, none contacted.

Outputs: `results/p2_verify/` (per-node stats, specificity + null, verdict JSON, figure);
results doc `docs/P2_WP5_target_verification_results.md`.
