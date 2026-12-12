# Phase 2 wet-lab shopping list

*Derived from the Phase 1 structural identifiability analysis (`results/structural_identifiability.json`). Not a wish list: each item is the measurement that pins one otherwise-unidentifiable direction.*

- Unknown vesicle-channel parameters: **5** (q, c, k_up, eta, gsurf)
- Identifiable from the recipient readout alone: **1** (a single lumped product)
- Independent measurements still required: **4**

## Rank ladder (each assay raises identifiable dimension by one)

| observables | identifiable combinations |
|---|---|
| y | 1 / 5 |
| y, E | 2 / 5 |
| y, E, c | 3 / 5 |
| y, E, c, kup | 4 / 5 |
| y, E, c, kup, eta | 5 / 5 |

## The assays

### q  (EV release per cell)
- **Assay:** Donor EV-release quantification
- **Method:** Nanoparticle tracking analysis (NTA) / tunable resistive pulse sensing on conditioned medium, normalised per donor cell
- **Pins:** release magnitude
- *Note:* Also obtainable as the EV concentration E in the niche fluid (e.g. BALF NTA), which fixes the same release group given known volume and clearance.

### c  (cargo copies per particle)
- **Assay:** Single-particle cargo quantification
- **Method:** Single-molecule / digital counting of the candidate cargo per vesicle (e.g. single-EV RNA/protein counting, ddPCR on size-sorted fractions)
- **Pins:** loading magnitude
- *Note:* For miRNA cargo the plausibility filter (Chevillet ~0.008 copies/exosome) already predicts this will be small; measuring c either confirms infeasibility or identifies the rare loaded subpopulation.

### kup (uptake coefficient)
- **Assay:** Labelled-EV uptake kinetics
- **Method:** Fluorescent/lipid-labelled EVs added to recipient cells; time-resolved internalised-particle counting per recipient cell
- **Pins:** uptake magnitude
- *Note:* Label-transfer artefacts (free dye, surface sticking) must be controlled; this assay measures uptake, NOT functional delivery.

### eta (functional cytosolic delivery)
- **Assay:** Functional cytosolic-delivery reporter  [THE PIVOTAL ASSAY]
- **Method:** A reporter that fires only on FUNCTIONAL cargo release into the cytosol -- a validated functional-transfer design, e.g. a cytosolic luciferase content-release assay (Bonsergent et al. 2021, Nat Commun, Lavieu group) or a Cre / 'Traffic-Light' functional-transfer reporter (CROSS-FIRE; VSV-G + CD63-Cre, El Andaloussi / Vader groups), ideally with a fusogen-positive (VSV-G) control arm.
- **Pins:** delivery efficiency AND, with the readout, the surface gain gsurf
- *Note:* This is the one measurement that no other assay substitutes for. The structural analysis shows the LAST unidentifiable pair, after q, c and kup are known, is (eta vs gsurf): delivery efficiency versus the surface route. Only a functional cytosolic-delivery reporter breaks it. CAVEAT: a simple CD63-NanoLuc membrane tag is NOT reliable here -- its cytosolic signal is ~background (Bonsergent 2021) and cargo release from CD63-EVs is contested (bioRxiv 2025); use a validated functional-transfer readout.

## The one thing measurement cannot settle: world C

**Channel-separating perturbation (not a measurement).**

With readout only, rank=1 of 5. The delivery product (eta*c*kup*q) and the surface gain (gsurf) both raise y the same way: no measurement of y, at any precision, attributes the response to cytosolic delivery versus surface engagement. Distinguishing world C requires a channel-separating PERTURBATION, not a better readout.

Design (three arms):
- EV depletion arm (remove vesicles; soluble/surface ligands retained) 
- Cargo neutralisation arm (vesicles present, cargo function blocked) 
- Surface-receptor blockade arm (block the candidate surface receptor) 

If the readout survives EV depletion but falls under surface-receptor blockade, the response is world C (surface), not cytosolic delivery. If it falls under EV depletion and cargo neutralisation but not receptor blockade, delivery is implicated. The arms dissociate the routes that no steady-state readout can.
