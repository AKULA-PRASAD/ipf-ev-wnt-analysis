"""
WP4 execution: test the coupled niche model against gate G4.

Tests (see docs/WP4_scoping_brief.md):
  T1  single-driver multivariate shift: does increasing ONE driver (injury I)
      reproduce the SIGN of every replicated WP1 shift (down AT2, up AB, down AT1,
      up MyoF)? -- coupled vs a no-coupling (no inter-cell feedback) baseline.
  T1b emergence/bistability: dose-response shape and hysteresis (does coupling
      produce switch-like emergence of the aberrant state / a self-sustaining
      fibrotic state that injury-only cannot?).
  ID  identifiability-before-fitting: rank of the steady-state sensitivity matrix.
  T2  known perturbation directions (6; 3 held-out) vs a random-sign baseline,
      with calibrated abstention for sub-threshold effects.

Honest by construction: directions the model was BUILT from are flagged; the
non-trivial results are single-driver multivariate consistency, the coupling
contrast, and the held-out perturbations. Output: results/wp4/*.{json,csv}, md-ready.
"""
from __future__ import annotations
import json, os
import numpy as np
import pandas as pd

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from hdt_phase1.niche_model import (DEFAULTS, I_IPF, with_params, steady_state,
                                    composition)

OUT = os.path.join(ROOT, "results", "wp4")
os.makedirs(OUT, exist_ok=True)

# WP1 replicated directions (control -> IPF), the targets for T1
WP1_DIR = {"AT2_frac": "down", "AB_frac": "up", "AT1_frac": "down", "MyoF_frac": "up"}


def sign(x, tol=1e-6):
    return "up" if x > tol else ("down" if x < -tol else "flat")


def multivariate_shift(coupled=True):
    ctl = composition(steady_state(with_params(I=DEFAULTS["I"]), coupled=coupled))
    ipf = composition(steady_state(with_params(I=I_IPF), coupled=coupled))
    out = {}
    for k in WP1_DIR:
        d = ipf[k] - ctl[k]
        out[k] = dict(control=round(ctl[k], 3), ipf=round(ipf[k], 3),
                      delta=round(d, 3), dir=sign(d), target=WP1_DIR[k],
                      match=sign(d) == WP1_DIR[k])
    n_match = sum(v["match"] for v in out.values())
    return out, n_match, ctl, ipf


def dose_response(coupled=True, Igrid=None):
    if Igrid is None:
        Igrid = np.linspace(0.0, 3.0, 31)
    rows = []
    for I in Igrid:
        c = composition(steady_state(with_params(I=I), coupled=coupled))
        rows.append(dict(I=round(float(I), 3), AB=c["AB_frac"], MyoF=c["MyoF_frac"],
                         AT2=c["AT2_frac"], AT1=c["AT1_frac"], S=c["S"]))
    return pd.DataFrame(rows)


def hysteresis(coupled=True):
    """Ramp I up to high then back down, carrying state; detect a self-sustaining
    fibrotic branch (AB high at low I only if reached from above)."""
    from hdt_phase1.niche_model import rhs, STATE
    from scipy.integrate import solve_ivp
    y = [0.4, 0.02, 0.0, 0.3, 0.1, 0.1, 0.05, 0.1]
    up = np.linspace(0.1, 3.0, 20); down = up[::-1]
    def settle(y, I):
        p = with_params(I=I)
        sol = solve_ivp(rhs, (0, 1500), y, args=(p, coupled), method="BDF",
                        rtol=1e-8, atol=1e-10)
        return np.maximum(sol.y[:, -1], 0)
    ab_up, ab_dn = [], []
    for I in up:
        y = settle(y, I); epi = y[0]+y[1]+y[2]+y[3]; ab_up.append(y[2]/epi if epi>0 else 0)
    for I in down:
        y = settle(y, I); epi = y[0]+y[1]+y[2]+y[3]; ab_dn.append(y[2]/epi if epi>0 else 0)
    # compare AB at the lowest I on the way down vs up
    gap = float(ab_dn[-1] - ab_up[0])
    return dict(ab_low_from_below=round(ab_up[0], 3), ab_low_from_above=round(ab_dn[-1], 3),
                hysteresis_gap=round(gap, 3), bistable=gap > 0.05)


def identifiability():
    """Rank of the sensitivity matrix d(steady-state composition)/d(param) at the
    IPF regime. Low rank => many parameter combinations unidentifiable from
    composition alone (identifiability check)."""
    keys = [k for k in DEFAULTS if k != "I"]
    base_p = with_params(I=I_IPF)
    base = composition(steady_state(base_p))
    outvars = ["AT2_frac", "T_frac", "AB_frac", "AT1_frac", "MyoF_frac", "Mac", "S", "ECM"]
    y0 = np.array([base[v] for v in outvars])
    J = np.zeros((len(outvars), len(keys)))
    for j, k in enumerate(keys):
        p = dict(base_p); h = abs(p[k]) * 0.02 + 1e-4
        p[k] += h
        c = composition(steady_state(p))
        y1 = np.array([c[v] for v in outvars])
        J[:, j] = (y1 - y0) / h
    # scale columns (parameters) to relative sensitivities
    scales = np.array([abs(base_p[k]) + 1e-9 for k in keys])
    Jr = J * scales
    s = np.linalg.svd(Jr, compute_uv=False)
    tol = s.max() * 1e-3
    rank = int((s > tol).sum())
    return dict(n_params=len(keys), n_outputs=len(outvars),
                rank=rank, singular_values=[round(float(v), 4) for v in s],
                identifiable_fraction=round(rank / len(keys), 2))


# ---- T2 perturbations: (name, overrides vs IPF, readout, expected, held_out) ----
def perturbations():
    I = I_IPF
    base = composition(steady_state(with_params(I=I)))
    specs = [
        ("P1 up injury/TGFb", dict(I=I * 2), ["AB_frac", "MyoF_frac", "AT1_frac"],
         {"AB_frac": "up", "MyoF_frac": "up", "AT1_frac": "down"}, False),
        ("P2 up resolution r0", dict(r0=DEFAULTS["r0"] * 3), ["AB_frac", "ECM"],
         {"AB_frac": "down", "ECM": "down"}, False),
        ("P3 macrophage depletion", dict(k_mac=DEFAULTS["k_mac"] * 0.1), ["MyoF_frac", "ECM"],
         {"MyoF_frac": "down", "ECM": "down"}, False),
        ("P4 anti-fibrotic (down k_myo)", dict(k_myo=DEFAULTS["k_myo"] * 0.3), ["MyoF_frac", "ECM"],
         {"MyoF_frac": "down", "ECM": "down"}, True),
        ("P5 up AT2 senescence (down p_at2)", dict(p_at2=DEFAULTS["p_at2"] * 0.4),
         ["AB_frac", "AT1_frac"], {"AB_frac": "up", "AT1_frac": "down"}, True),
        ("P6 block AB->S (bS_ab=0)", dict(bS_ab=0.0), ["MyoF_frac", "ECM"],
         {"MyoF_frac": "down", "ECM": "down"}, True),
    ]
    rows = []
    for name, ov, readouts, expected, held in specs:
        p = with_params(I=I); p.update(ov)
        c = composition(steady_state(p))
        for rk in readouts:
            rel = (c[rk] - base[rk]) / (abs(base[rk]) + 1e-9)
            d = "abstain" if abs(rel) < 0.02 else sign(c[rk] - base[rk])
            rows.append(dict(perturbation=name, held_out=held, readout=rk,
                             expected=expected[rk], observed=d,
                             rel_change=round(float(rel), 3),
                             match=(d == expected[rk])))
    return rows, base


def main():
    res = {}
    # T1 coupled
    t1, n1, ctl, ipf = multivariate_shift(coupled=True)
    t1nc, n1nc, _, _ = multivariate_shift(coupled=False)
    res["T1_coupled"] = dict(detail=t1, n_match=n1, n_targets=len(WP1_DIR))
    res["T1_nocoupling"] = dict(detail=t1nc, n_match=n1nc, n_targets=len(WP1_DIR))
    print(f"T1 multivariate shift: coupled {n1}/4 directions, no-coupling {n1nc}/4")
    for k, v in t1.items():
        print(f"   {k:10s} ctl={v['control']:.3f} ipf={v['ipf']:.3f} "
              f"{v['dir']:4s} (target {v['target']}) {'OK' if v['match'] else 'X'}")

    # T1b emergence + hysteresis
    dr_c = dose_response(coupled=True); dr_nc = dose_response(coupled=False)
    dr_c.to_csv(os.path.join(OUT, "dose_response_coupled.csv"), index=False)
    dr_nc.to_csv(os.path.join(OUT, "dose_response_nocoupling.csv"), index=False)
    # switch sharpness = max dAB/dI
    sharp_c = float(np.max(np.abs(np.diff(dr_c["AB"]) / np.diff(dr_c["I"]))))
    sharp_nc = float(np.max(np.abs(np.diff(dr_nc["AB"]) / np.diff(dr_nc["I"]))))
    hy = hysteresis(coupled=True); hy_nc = hysteresis(coupled=False)
    res["T1b_emergence"] = dict(max_dAB_dI_coupled=round(sharp_c, 3),
                                max_dAB_dI_nocoupling=round(sharp_nc, 3),
                                hysteresis_coupled=hy, hysteresis_nocoupling=hy_nc)
    print(f"T1b emergence: max dAB/dI coupled={sharp_c:.2f} vs no-coupling={sharp_nc:.2f} | "
          f"bistable coupled={hy['bistable']} (gap={hy['hysteresis_gap']}) "
          f"nocoupling={hy_nc['bistable']}")

    # ID
    idres = identifiability()
    res["identifiability"] = idres
    print(f"ID: steady-state sensitivity rank {idres['rank']}/{idres['n_params']} "
          f"params identifiable ({idres['identifiable_fraction']*100:.0f}%)")

    # T2
    t2rows, base = perturbations()
    res["T2_perturbations"] = t2rows
    nmatch = sum(r["match"] for r in t2rows); ntot = len(t2rows)
    nheld = sum(r["match"] for r in t2rows if r["held_out"])
    nheld_tot = sum(1 for r in t2rows if r["held_out"])
    res["T2_summary"] = dict(matched=nmatch, total=ntot,
                             held_out_matched=nheld, held_out_total=nheld_tot,
                             random_baseline=0.5)
    print(f"T2 perturbation directions: {nmatch}/{ntot} match "
          f"(held-out {nheld}/{nheld_tot}; random baseline 50%)")
    for r in t2rows:
        print(f"   [{'held' if r['held_out'] else 'cons'}] {r['perturbation']:32s} "
              f"{r['readout']:9s} exp={r['expected']:5s} obs={r['observed']:7s} "
              f"{'OK' if r['match'] else 'X'}")

    pd.DataFrame(t2rows).to_csv(os.path.join(OUT, "perturbations.csv"), index=False)
    with open(os.path.join(OUT, "wp4_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("\nwrote results/wp4/*.{json,csv}")
    return res


if __name__ == "__main__":
    main()
