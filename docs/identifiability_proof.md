# Phase 1 — Structural identifiability of the vesicle-transfer channel

*Structural-identifiability analysis of the minimal vesicle-transfer model (computational only, IPF niche). Working deliverable, 2026-12-12 (falsify-first, identifiability-before-fitting, no-overclaim).*

---

## The question this answers

The project's defining premise is separating **vesicle-mediated** from
**soluble/surface** signalling in a human disease niche. Before fitting any such
model to data, identifiability-first analysis requires us to ask: *if the model were true, could its
parameters even be recovered from the measurements we can make?*

This document answers that for the minimal vesicle-transfer model — the smallest
model in which the question is well-posed. If identifiability fails here, it
fails for every richer model that contains this one.

**Result, stated plainly:** from the recipient readout alone, the vesicle
channel is **not identifiable**. Four multiplicative factors collapse to a single
product, and vesicle *delivery* is confounded with *surface* signalling. This is
proven two independent ways (symbolic rank, numerical profile likelihood) and
converts cleanly into a scoped Phase 2 experiment.

---

## The model

Donor cells shed EVs; EVs disperse, are taken up, and a fraction of cargo
escapes to act in the recipient; a reporter reads the functional cargo. A
parallel surface route lets the vesicle drive the same readout with no cytosolic
delivery (the surface-route scenario).

Unknowns: `q` (release/cell), `c` (cargo/particle), `k_up` (uptake),
`eta` (functional delivery efficiency), `gsurf` (surface gain).
Known constants: donor/recipient counts, volume, clearance, degradation,
reporter scale. Steady state:

```
E_ss = q·Nd / (V·(kclear + k_up·Nr))         EV concentration
X_ss = eta·c·k_up·E_ss / kdeg                 delivered cytosolic cargo
S_ss = gsurf·k_up·E_ss                        surface route
y    = alpha·(X_ss + S_ss)                    recipient readout
```

Implementation: `src/hdt_phase1/vesicle_model.py`.

---

## Proof 1 — structural (symbolic)  ·  `analysis/01_structural_identifiability.py`

We test the identifiability rank condition: the sensitivity matrix
`S_ij = d ln(observable_i) / d ln(parameter_j)` has full column rank iff the
parameters are locally identifiable. Rank deficiency = unidentifiable
directions. Evaluated symbolically (sympy) at a generic point.

**Delivery-only world, readout only.** The sensitivities of `ln y` to
`(q, c, k_up, eta)` are `(1, 1, 0.909, 1)`: all four enter together. Only the
product `Π = q·c·k_up·eta` is identifiable; three independent product-preserving
directions are not. **Worlds A (many light vesicles, efficient) and B (few heavy
vesicles, inefficient) are two points on this manifold** — identical readout.

> Honest detail: `k_up`'s exponent is 0.909, not 1.0, because recipient uptake
> slightly depletes the shared EV pool (`k_up·Nr` in the denominator). The
> product is *exact* only in the regime `k_up·Nr ≪ kclear`. Outside it `k_up`
> becomes *weakly* identifiable from depletion — which only strengthens the case
> for measuring it directly.

**Full model, rank climbs as assays are added:**

| observables | identifiable combinations |
|---|---|
| readout `y` | **1 / 5** |
| `y` + EV concentration `E` | 2 / 5 |
| `y, E` + cargo `c` | 3 / 5 |
| `y, E, c` + uptake `k_up` | 4 / 5 |
| `y, E, c, k_up` + delivery `eta` | **5 / 5** |

The **last** unidentifiable pair to fall — after `q`, `c`, `k_up` are all known —
is `(eta vs gsurf)`: functional delivery versus the surface route. **Only the
cytosolic-delivery reporter resolves it.** The proof *derives* the pivotal role
of the η assay; it is not asserted.

---

## Proof 2 — numerical (profile likelihood)  ·  `analysis/02_profile_likelihood.py`

Structural rank is an exact-data statement. Does the degeneracy bite with real,
noisy data? We simulate a 12-point donor-dose titration at 5% multiplicative
noise (near-perfect) and profile each quantity.

| profiled quantity | Δ(neg-log-lik) over ±2 decades | verdict |
|---|---|---|
| `q` | 0.000 | flat — not identifiable |
| `c` | 0.000 | flat — not identifiable |
| `k_up` | 0.000 | flat — not identifiable |
| `eta` | 0.000 | flat — not identifiable |
| **product `q·c·k_up·eta`** | **≈ 5.1 × 10⁴** | **sharp — identifiable** |
| `q` *after* adding an EV-release assay | ≈ 1.2 × 10³ | sharp — identifiable |

(95% CI threshold = 1.92.) Figure: `results/figures/profile_likelihood.png`.
Individual factors are flat to machine precision; the product is pinned sharply;
one added assay snaps one factor into identifiability. The numerical picture and
the symbolic rank agree exactly.

---

## From the wall to the plan — the identifiability turn

Public data cannot prove a vesicle mechanism (no public measurement of EV
release rate or cargo-per-cell in human IPF lung). Rather than abandon the
channel, Phase 1 delivers what the structure *can* support:

1. **This identifiability proof** — the vesicle channel is a product, and
   delivery-vs-surface is confounded, from readout alone.
2. **Wet-lab shopping list** (`results/wetlab_shopping_list.md`) — the four
   independent assays that pin the four factors, read directly off the rank
   ladder, with the η reporter flagged as pivotal and world C flagged as needing
   a **perturbation**, not a measurement.
3. **Stoichiometric plausibility filter** — Chevillet (~0.008 miRNA
   copies/exosome, VERIFIED, PNAS 2014) bounds how many vesicles an miRNA
   mechanism would need; down-ranks infeasible channels without identifying any
   parameter. Scoped to the exosomal-miRNA fraction (larger microvesicles may
   carry more); does not touch the surface-protein WNT5A edge.
4. **Confound-controlled residual** (reuse `pathway-audit`) — fit the
   soluble/spatial/composition model, report the unexplained residual as the
   pre-registered, quantified target for the Phase 2 experiment.

**Roadmap consequence (already ratified):** Gate G3 ("vesicle and soluble
separable") belongs to **Phase 2**, because it is experiment-dependent — this
proof shows exactly why.

---

## Honest limits (stated in every output)

- This is a **minimal** model. A real niche has many cargoes, cell types and
  feedbacks; those make identifiability *harder*, never easier. The negative
  result is therefore conservative and robust.
- The nominal constants are order-of-magnitude placeholders; the identifiability
  *structure* does not depend on them, but any future quantitative claim does and
  must use measured values.
- The proof is of **local** structural identifiability at a generic point —
  standard practice, sufficient for the degeneracy claim. Global methods
  (differential algebra) would only confirm it.
- Phase 1 makes **no** claim of vesicle causality or an EV-vs-soluble partition.
  Framed throughout as a model-development study.

---

## Reproduce

```bash
pip install -r requirements.txt
python analysis/01_structural_identifiability.py   # symbolic rank ladder
python analysis/02_profile_likelihood.py           # numeric profiles + figure
python analysis/03_wetlab_shopping_list.py          # derived Phase 2 assays
python -m pytest tests/ -v                          # locks the degeneracy claims
```
