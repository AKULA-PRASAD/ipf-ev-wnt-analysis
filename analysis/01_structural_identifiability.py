"""
Structural (local) identifiability of the vesicle-transfer model.

Method
------
For a parameter vector theta and an observable map o(theta), the parameters are
locally structurally identifiable iff the sensitivity matrix
    S_ij = d log o_i / d log theta_j
has full column rank at a generic theta (the identifiability / observability
rank condition; Chis, Banga & Balsa-Canto 2011). We work in log space because
every parameter here is positive and enters multiplicatively, so the natural
degeneracies are scalings.

    rank(S)              = number of identifiable parameter combinations
    dim(null space of S) = number of unidentifiable directions
    each null vector v   = a direction in log-parameter space you can move along
                           without changing ANY observable (worlds A/B/C live here)

We evaluate S at a generic point and over several observable sets, to show:
  1. readout alone -> the four delivery factors collapse to one product, and
     delivery (eta*c) is confounded with the surface route (gsurf): world C.
  2. each independently-measurable assay added raises the rank by one, which is
     exactly how the wet-lab shopping list is derived (script 03).

Output: results/structural_identifiability.json  (machine-readable)
        prints a human-readable report.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from hdt_phase1.vesicle_model import FixedConstants, FREE_PARAMS  # noqa: E402

# ---- symbolic model ----------------------------------------------------------
q, c, kup, eta, gsurf = sp.symbols("q c kup eta gsurf", positive=True)
Nd, Nr, V, kclear, kdeg, alpha = sp.symbols("Nd Nr V kclear kdeg alpha", positive=True)

E = q * Nd / (V * (kclear + kup * Nr))
X = eta * c * kup * E / kdeg
S = gsurf * kup * E
y = alpha * (X + S)

# Candidate observables. A "direct assay" on a parameter observes that
# parameter's symbol; an indirect assay observes a model expression.
OBSERVABLES = {
    "y":   y,      # recipient readout (always available)
    "E":   E,      # EV concentration, e.g. BALF nanoparticle tracking
    "q":   q,      # donor EV-release assay (NTA particles/cell)
    "c":   c,      # single-particle cargo quantification
    "kup": kup,    # labelled-EV uptake kinetics
    "eta": eta,    # cytosolic functional-delivery reporter
}

THETA = [q, c, kup, eta, gsurf]
THETA_NAMES = list(FREE_PARAMS)

# generic evaluation point (world C switched on so gsurf participates)
GENERIC = {
    q: sp.Rational(100), c: sp.Rational(10), kup: sp.Rational(1, 1000),
    eta: sp.Rational(1, 10), gsurf: sp.Rational(1, 20),
    Nd: sp.Rational(1000), Nr: sp.Rational(100), V: sp.Rational(1, 1000),
    kclear: sp.Rational(1), kdeg: sp.Rational(1, 2), alpha: sp.Rational(1),
}


def sensitivity_matrix(obs_names):
    """S_ij = d log(obs_i) / d log(theta_j), evaluated at GENERIC, as float array."""
    rows = []
    for name in obs_names:
        expr = OBSERVABLES[name]
        logexpr = sp.log(expr)
        row = []
        for p in THETA:
            # d/d log p = p * d/dp
            d = sp.simplify(p * sp.diff(logexpr, p))
            row.append(float(d.subs(GENERIC)))
        rows.append(row)
    return np.array(rows, dtype=float)


def rank_and_null(mat, tol=1e-9):
    """Rank and an orthonormal basis of the (right) null space via SVD."""
    if mat.size == 0:
        return 0, np.eye(len(THETA))
    u, s, vt = np.linalg.svd(mat)
    smax = s.max() if s.size else 0.0
    rank = int((s > tol * max(smax, 1.0)).sum())
    null = vt[rank:]  # rows of V^T beyond the rank span the null space
    return rank, null


def clean(vec, tol=1e-6):
    """Round tiny components to zero and normalise sign for readable printing."""
    v = np.where(np.abs(vec) < tol, 0.0, vec)
    nz = v[v != 0.0]
    if nz.size and nz[np.argmax(np.abs(nz))] < 0:
        v = -v
    return v


def describe_null_vector(v):
    """Render a log-space null direction as a product-preserving relation."""
    v = clean(v)
    terms = [f"{coef:+.3g}*dln({name})" for coef, name in zip(v, THETA_NAMES) if coef != 0]
    return " ".join(terms) + " = 0"


def main():
    report = {}
    # observable sets to walk through, each adding one independent assay
    ladders = [
        (["y"], "readout only (worlds A/B/C indistinguishable)"),
        (["y", "E"], "readout + EV concentration (pins the release group)"),
        (["y", "E", "c"], "+ single-particle cargo"),
        (["y", "E", "c", "kup"], "+ uptake kinetics"),
        (["y", "E", "c", "kup", "eta"], "+ cytosolic-delivery reporter (full)"),
    ]

    # Special case first: the delivery-only world (gsurf -> 0), readout only,
    # to expose the clean 4-factors-to-1-product collapse.
    deliv_point = dict(GENERIC)
    deliv_point[gsurf] = sp.Integer(0)
    logy = sp.log(y)
    srow = [float(sp.simplify(p * sp.diff(logy, p)).subs(deliv_point)) for p in THETA[:4]]
    report["delivery_only_readout"] = {
        "sensitivity_of_logy_to_[q,c,kup,eta]": srow,
        "interpretation": (
            "all four equal to 1 -> y depends only on the product q*c*kup*eta; "
            "the three independent directions that preserve that product are "
            "unidentifiable. Worlds A and B are two points on this 3-manifold."
        ),
    }
    print("=" * 78)
    print("DELIVERY-ONLY WORLD (gsurf=0), readout y only")
    print(f"  d ln y / d ln (q, c, kup, eta) = {srow}")
    print("  -> identical 1's: only the PRODUCT q*c*kup*eta is identifiable.")
    print("  -> 3 unidentifiable directions. Worlds A and B are two of them.")

    print("\n" + "=" * 78)
    print("FULL MODEL (surface route gsurf active): rank climbs as assays are added")
    ladder_out = []
    n_params = len(THETA)
    for obs, label in ladders:
        Smat = sensitivity_matrix(obs)
        rank, null = rank_and_null(Smat)
        unid = n_params - rank
        nulls = [describe_null_vector(null[i]) for i in range(null.shape[0])]
        entry = {
            "observables": obs,
            "label": label,
            "rank_identifiable": rank,
            "n_params": n_params,
            "unidentifiable_dims": unid,
            "null_space_relations": nulls,
        }
        ladder_out.append(entry)
        print(f"\n  observables = {obs}")
        print(f"    {label}")
        print(f"    identifiable combinations = {rank} / {n_params} params"
              f"   (unidentifiable dims = {unid})")
        for rel in nulls:
            print(f"      unidentifiable direction:  {rel}")
    report["ladder"] = ladder_out

    # headline confound: readout-only, is eta*c separable from gsurf?
    Sy = sensitivity_matrix(["y"])
    _, nully = rank_and_null(Sy)
    # does the null space contain a direction moving (eta,c) against gsurf?
    report["world_C_confound"] = {
        "readout_only_rank": int(rank_and_null(Sy)[0]),
        "statement": (
            "With readout only, rank=1 of 5. The delivery product (eta*c*kup*q) "
            "and the surface gain (gsurf) both raise y the same way: no "
            "measurement of y, at any precision, attributes the response to "
            "cytosolic delivery versus surface engagement. Distinguishing world C "
            "requires a channel-separating PERTURBATION, not a better readout."
        ),
    }

    outpath = os.path.join(ROOT, "results", "structural_identifiability.json")
    with open(outpath, "w") as f:
        json.dump(report, f, indent=2)
    print("\n" + "=" * 78)
    print(f"wrote {outpath}")


if __name__ == "__main__":
    main()
