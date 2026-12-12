"""
Derive the Phase 2 wet-lab shopping list from the identifiability structure.

This is not a wish list. It is read directly off the rank ladder in
results/structural_identifiability.json: the recipient readout supplies ONE
identifiable combination of five unknowns, so four independent measurements are
required to pin the rest, and the analysis says exactly which assay pins which
direction -- and which degeneracy no measurement can resolve without a
perturbation.

Output: results/wetlab_shopping_list.md
        results/wetlab_shopping_list.json
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

with open(os.path.join(ROOT, "results", "structural_identifiability.json")) as f:
    STRUCT = json.load(f)

# the rank ladder: each added observable raises identifiable dim by one
LADDER = STRUCT["ladder"]
final = LADDER[-1]
assert final["unidentifiable_dims"] == 0, "full set should be identifiable"

# map each assay to the parameter it pins and what it physically is
ASSAYS = [
    {
        "parameter": "q  (EV release per cell)",
        "assay": "Donor EV-release quantification",
        "method": "Nanoparticle tracking analysis (NTA) / tunable resistive "
                  "pulse sensing on conditioned medium, normalised per donor cell",
        "pins_direction": "release magnitude",
        "note": "Also obtainable as the EV concentration E in the niche fluid "
                "(e.g. BALF NTA), which fixes the same release group given known "
                "volume and clearance.",
    },
    {
        "parameter": "c  (cargo copies per particle)",
        "assay": "Single-particle cargo quantification",
        "method": "Single-molecule / digital counting of the candidate cargo per "
                  "vesicle (e.g. single-EV RNA/protein counting, ddPCR on size-"
                  "sorted fractions)",
        "pins_direction": "loading magnitude",
        "note": "For miRNA cargo the plausibility filter (Chevillet ~0.008 "
                "copies/exosome) already predicts this will be small; measuring c "
                "either confirms infeasibility or identifies the rare loaded "
                "subpopulation.",
    },
    {
        "parameter": "kup (uptake coefficient)",
        "assay": "Labelled-EV uptake kinetics",
        "method": "Fluorescent/lipid-labelled EVs added to recipient cells; "
                  "time-resolved internalised-particle counting per recipient cell",
        "pins_direction": "uptake magnitude",
        "note": "Label-transfer artefacts (free dye, surface sticking) must be "
                "controlled; this assay measures uptake, NOT functional delivery.",
    },
    {
        "parameter": "eta (functional cytosolic delivery)",
        "assay": "Functional cytosolic-delivery reporter  [THE PIVOTAL ASSAY]",
        "method": "A reporter that fires only on FUNCTIONAL cargo release into the "
                  "cytosol -- a validated functional-transfer design, e.g. a "
                  "cytosolic luciferase content-release assay (Bonsergent et al. "
                  "2021, Nat Commun, Lavieu group) or a Cre / 'Traffic-Light' "
                  "functional-transfer reporter (CROSS-FIRE; VSV-G + CD63-Cre, "
                  "El Andaloussi / Vader groups), ideally with a fusogen-positive "
                  "(VSV-G) control arm.",
        "pins_direction": "delivery efficiency AND, with the readout, the surface "
                          "gain gsurf",
        "note": "This is the one measurement that no other assay substitutes for. "
                "The structural analysis shows the LAST unidentifiable pair, after "
                "q, c and kup are known, is (eta vs gsurf): delivery efficiency "
                "versus the surface route. Only a functional cytosolic-delivery "
                "reporter breaks it. CAVEAT: a simple CD63-NanoLuc membrane tag is "
                "NOT reliable here -- its cytosolic signal is ~background "
                "(Bonsergent 2021) and cargo release from CD63-EVs is contested "
                "(bioRxiv 2025); use a validated functional-transfer readout.",
    },
]

# world C cannot be settled by measurement alone -- needs a perturbation
PERTURBATION = {
    "requirement": "Channel-separating perturbation (not a measurement)",
    "why": STRUCT["world_C_confound"]["statement"],
    "design": [
        "EV depletion arm (remove vesicles; soluble/surface ligands retained) ",
        "Cargo neutralisation arm (vesicles present, cargo function blocked) ",
        "Surface-receptor blockade arm (block the candidate surface receptor) ",
    ],
    "logic": "If the readout survives EV depletion but falls under surface-receptor "
             "blockade, the response is world C (surface), not cytosolic delivery. "
             "If it falls under EV depletion and cargo neutralisation but not "
             "receptor blockade, delivery is implicated. The arms dissociate the "
             "routes that no steady-state readout can.",
}


def main():
    report = {
        "unknowns": STRUCT["ladder"][0]["n_params"],
        "identifiable_from_readout_alone": LADDER[0]["rank_identifiable"],
        "independent_assays_required": final["n_params"] - LADDER[0]["rank_identifiable"],
        "rank_ladder": [
            {"observables": e["observables"], "identifiable": e["rank_identifiable"]}
            for e in LADDER
        ],
        "assays": ASSAYS,
        "world_C_perturbation": PERTURBATION,
    }
    with open(os.path.join(ROOT, "results", "wetlab_shopping_list.json"), "w") as f:
        json.dump(report, f, indent=2)

    lines = []
    lines.append("# Phase 2 wet-lab shopping list")
    lines.append("")
    lines.append("*Derived from the Phase 1 structural identifiability analysis "
                 "(`results/structural_identifiability.json`). Not a wish list: "
                 "each item is the measurement that pins one otherwise-"
                 "unidentifiable direction.*")
    lines.append("")
    lines.append(f"- Unknown vesicle-channel parameters: **{report['unknowns']}** "
                 "(q, c, k_up, eta, gsurf)")
    lines.append(f"- Identifiable from the recipient readout alone: "
                 f"**{report['identifiable_from_readout_alone']}** "
                 "(a single lumped product)")
    lines.append(f"- Independent measurements still required: "
                 f"**{report['independent_assays_required']}**")
    lines.append("")
    lines.append("## Rank ladder (each assay raises identifiable dimension by one)")
    lines.append("")
    lines.append("| observables | identifiable combinations |")
    lines.append("|---|---|")
    for e in LADDER:
        lines.append(f"| {', '.join(e['observables'])} | "
                     f"{e['rank_identifiable']} / {e['n_params']} |")
    lines.append("")
    lines.append("## The assays")
    lines.append("")
    for a in ASSAYS:
        lines.append(f"### {a['parameter']}")
        lines.append(f"- **Assay:** {a['assay']}")
        lines.append(f"- **Method:** {a['method']}")
        lines.append(f"- **Pins:** {a['pins_direction']}")
        lines.append(f"- *Note:* {a['note']}")
        lines.append("")
    lines.append("## The one thing measurement cannot settle: world C")
    lines.append("")
    lines.append(f"**{PERTURBATION['requirement']}.**")
    lines.append("")
    lines.append(PERTURBATION["why"])
    lines.append("")
    lines.append("Design (three arms):")
    for d in PERTURBATION["design"]:
        lines.append(f"- {d}")
    lines.append("")
    lines.append(PERTURBATION["logic"])
    lines.append("")

    md = "\n".join(lines)
    with open(os.path.join(ROOT, "results", "wetlab_shopping_list.md"), "w") as f:
        f.write(md)

    print(md)
    print("\nwrote results/wetlab_shopping_list.{md,json}")


if __name__ == "__main__":
    main()
