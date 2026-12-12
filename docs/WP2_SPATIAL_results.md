# WP2-spatial results — testing the WP3 "adjacency assumed" limitation on public spatial data

*Spatial co-localisation analysis. Code: `analysis/wp2_spatial_colocalization.py`. Data: GSE292956 (10x Visium, 3 donor + 2 IPF end-stage explant lungs; explicit `group:` labels). Figure: `results/wp2_spatial/colocalization.png`. A Xenium single-cell confirmation (GSE250346) follows in a companion section.*

---

## The question

WP3 graded 1,163 A-grade communication edges converging on the aberrant basaloid state, every one under the stated limitation **"adjacency assumed"** — senders and receivers were shown only to co-exist in a donor, never to be spatially adjacent. Public IPF spatial data now exists (a wall that moved since the Phase-1 synthesis), so we test the assumption directly:

> Does the aberrant basaloid receiver program spatially co-localize with — and sit adjacent to — the ECM/myofibroblast sender program, **more than chance**?

## Method (in one paragraph)

Per section, each Visium spot was scored for a **receiver** program (KRT17⁺/KRT5⁻ aberrant basaloid core: KRT17, CDKN1A/2A, GDF15, EPHB2, ITGB8, SFN, MMP7, PTGS2, COL17A1) and a **sender** program (myofibroblast + ECM-integrin: ACTA2, TAGLN, MYL9, CNN1, POSTN, CTGF, COL1A1/2, COL3A1, CTHRC1, FN1, TNC, MDK, LUM, DCN), reusing the WP1/WP3 signatures. Two tests, each with its own null:
- **Co-occurrence:** Spearman(receiver, sender) across spots, vs a score-permutation null **and** an **abundance-matched control** (20 random gene sets matched to each sender gene's expression rank — the pathway-audit specificity logic).
- **Adjacency-specific:** partial Spearman(receiver, *neighbour*-sender | *same-spot* sender) — does sender in a spot's hex-neighbours predict receiver **beyond** same-spot co-expression — vs a **position-permutation null** (spots shuffled over the fixed neighbour graph). This isolates true spatial adjacency from mere co-expression.

All tests are **within-section** (leakage control: no cross-section pooling); IPF/Donor from explicit metadata only.

## Results

| sample | group | n spots | co-occur ρ | abundance-matched ctrl | **z vs ctrl** | adjacency partial ρ | p (pos-perm) |
|---|---|---:|---:|---:|---:|---:|---:|
| cc0005-19 | Donor | 3,433 | +0.225 | +0.228 ± 0.025 | −0.11 | +0.092 | 0.001 |
| cc003-20 | Donor | 4,992 | +0.219 | +0.261 ± 0.031 | −1.34 | +0.157 | 0.001 |
| cc07_18 | Donor | 4,257 | +0.450 | +0.485 ± 0.018 | −1.96 | +0.188 | 0.001 |
| BB22_005 | **IPF** | 4,595 | +0.179 | +0.421 ± 0.055 | **−4.41** | +0.106 | 0.001 |
| BB22_19 | **IPF** | 4,704 | −0.104 | +0.189 ± 0.075 | **−3.92** | −0.018 | 0.885 |

### What this says (honestly)

1. **Co-occurrence is non-specific.** Receiver and sender co-vary spatially (raw ρ positive in 4/5), but in **every** section the association is **at or below an abundance-matched control** (z_vs_control negative throughout). The naive "they co-localize, p≈0" is a confound — any two abundant programs co-occur in dense fibrotic tissue. Against the right null it disappears, and in both IPF sections the receiver–sender pair co-occurs **markedly *less*** than random abundance-matched genes (z ≈ −3.9 and −4.4).

2. **A weak adjacency-specific signal exists — except where it matters most.** After removing same-spot co-expression, neighbour-sender still predicts receiver slightly (partial ρ +0.09…+0.19, significant vs position-permutation) in all three donors and one IPF section — a real but small spatial-adjacency effect. **It vanishes in the most fibrotic IPF section** (BB22_19: ρ = −0.02, p = 0.89).

3. **Verdict on the WP3 assumption:** public Visium data provides only **weak and inconsistent** support for the adjacency assumption, and **fails to support it in end-stage IPF** — precisely the context the WP3 edges describe. The limitation is **not resolved**; it is now *empirically characterized* rather than merely declared.

## Why this is not a clean refutation either (identifiability honesty)

Visium spots are **55 µm (~1–10 cells)**: "same spot" conflates co-expression with sub-spot adjacency, and two programs in *adjacent cells in different spots* would read as low co-occurrence. The known histology — aberrant basaloid epithelium lining fibroblastic foci — is exactly this adjacent-but-distinct arrangement, which spot-level data cannot resolve. So the non-specific co-occurrence is *consistent with* adjacent-but-distinct niches, and the test is **underpowered at this resolution and n** (2 IPF sections). The decisive test is single-cell: **Xenium neighbour-enrichment** (GSE250346), reported next.

## Consequence for the programme

- The WP3 communication map keeps its edge grades (built on replication + abundance-matched specificity), but its **"adjacency assumed" caveat is now evidence-backed, not hand-waved**: at spot resolution the inferred wiring is **not** specifically spatially supported, and is anti-supported in advanced IPF.
- This is fully consistent with the Phase-1 thesis: observational data — now including spatial — **maps co-existence but cannot specifically confirm the inferred wiring**, least of all in end-stage disease. It reinforces, not weakens, the case that mechanism must be measured (Phase 2).

## Limits (Visium section)

n = 5 sections (2 IPF); end-stage explant only; probe-based Visium (targeted); spot-level resolution; receiver/sender scores are signature means (not deconvolved cell fractions); adjacency tested on the hex graph only; no transport-mode or causal claim is made or implied. Spatial proximity is necessary-not-sufficient for direct signalling and is reported as such.

---

# Single-cell confirmation — Xenium (GSE250346)

*The decisive test the Visium spots could not resolve. Code: `analysis/wp2_xenium_adjacency.py`. Data: GSE250346 (10x Xenium, 343-gene lung-fibrosis panel, Banovich/Kropski), 2 Control + 2 Disease sections; per-transcript detections (qv ≥ 20) aggregated to cells (≥ 20 counts), typed by panel markers. Figure: `results/wp2_spatial/xenium_adjacency.png`.*

## Method

Cells typed from panel markers: **receiver** = epithelial (EPCAM⁺/KRT8⁺) ∧ KRT17⁺ ∧ **KRT5⁻** (true aberrant basaloid); **sender** = mesenchymal (COL1A1/ACTA2/CTHRC1⁺, EPCAM⁻/PTPRC⁻/KRT8⁻); **epi_other** = other epithelium (specificity control); **immune** = PTPRC⁺ (negative control). Two tests:
- **Neighbourhood enrichment** (kNN k=10, label-permutation null): #receiver–sender adjacencies vs chance.
- **Direct interface test** (the valid specificity test): among epithelial cells, do receiver cells have a higher fraction of sender neighbours than other epithelium? Mann–Whitney, two-sided.

## Results

| sample | group | cells | receiver | sender | sendfrac **receiver** | sendfrac **epi** | direction | p (MWU) |
|---|---|---:|---:|---:|---:|---:|:--:|---:|
| VUHD095 | Control | 12,261 | 117 | 1,845 | 0.086 | 0.129 | recv<epi | 3.5×10⁻⁴ |
| VUHD038 | Control | 6,600 | 7 | 1,657 | 0.229 | 0.227 | recv>epi | 0.85 (n_r=7, noise) |
| VUILD142MA | Disease | 13,277 | 268 | 3,415 | 0.199 | 0.228 | recv<epi | 0.011 |
| VUILD141MA | Disease | 44,382 | 1,616 | 7,266 | 0.074 | 0.109 | **recv<epi** | **2.8×10⁻¹⁷** |

### What this says (honestly)

1. **Epithelium and mesenchyme are compartmentalized** (both receiver→sender and epi→sender adjacency are depleted vs random) — expected tissue architecture.
2. **The aberrant basaloid state is not interface-seeking toward its inferred senders — the opposite.** By the valid per-cell test, receiver cells have **significantly fewer** ECM/myofibroblast-sender neighbours than bulk epithelium, in both well-powered sections (p = 0.011; p = 2.8×10⁻¹⁷) and one control (the 7-cell control is noise). The aberrant basaloid cells sit in the *least* stroma-adjacent epithelial positions.
3. **A methodological catch (discipline, not decoration).** The neighbourhood-enrichment z-score *subtraction* (Δz) suggested the reverse ("receiver less depleted → interface-seeking"). That was an **artifact of receiver's smaller cell count** (fewer cells → smaller |z|), not biology. The n-robust per-cell Mann–Whitney overturns it. The Δz values are retained in the output table flagged `n-confounded`; the direct test is authoritative.

## Combined verdict (Visium + Xenium)

**Public spatial data does not support — and at single-cell resolution argues against — direct cell–cell adjacency between the aberrant basaloid receiver and its dominant WP3 ECM–integrin / myofibroblast senders.** Co-occurrence is non-specific at spot level; at single-cell level the two populations are spatially segregated and the aberrant state is less stroma-adjacent than bulk epithelium.

**Crucial honest nuance (and the identifiability link):** the dominant WP3 ligands (collagens, TNC, MDK, laminins, FN1) are **secreted / matrix-deposited** and act at a distance — so spatial segregation **refutes a *contact-dependent* reading** of these edges but is **fully compatible with diffusible / matrix-mediated signalling across the epithelial–stromal interface.** Spatial proximity can neither confirm nor exclude signalling for secreted ligands; it only rules on contact. **Transport mode therefore remains unresolvable from observational data** — the exact wall the identifiability proof established, now reached from a second, independent direction.

## Consequence for the programme

- WP3's "adjacency assumed" caveat is now **empirically tested**: direct contact between the aberrant basaloid hub and its dominant senders is **not** spatially supported. The communication map stands as a replicated *co-expression/consensus* map whose edges must be read as "potential signalling, spatial directness not supported, mode unresolved."
- This **reinforces** the Phase-1 thesis from a new angle: richer observational data (spatial, single-cell) still **cannot confirm the inferred wiring or its mode** — it can only map and, here, *constrain*. Mechanism and transport mode must be measured (Phase 2); the wet-lab shopping list is unchanged and, if anything, better motivated.

## Limits (Xenium section)

n = 4 sections (2 disease), 1 control underpowered (7 receiver cells); targeted 343-gene panel (marker-based cell typing, not full-transcriptome clustering); cells built by transcript aggregation (centroid = mean detection position); kNN k=10 immediate neighbours (one spatial scale); disease = Vanderbilt ILD cohort (fibrotic ILD, IPF-spectrum, not all biopsy-confirmed IPF); no mode or causal claim. Proximity is necessary-not-sufficient for contact signalling, and absence of proximity does not exclude diffusible signalling.
