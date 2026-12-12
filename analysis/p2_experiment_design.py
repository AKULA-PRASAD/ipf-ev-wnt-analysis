"""
Phase-2 WP1: in-silico design + power analysis of the identifiability experiment.

Answers, before any bench work:
  (A) Readout-only null  -- reproduce the Phase-1 wall (eta unidentifiable).
  (B) Required-precision frontier -- over the eta-reporter CV, signal-to-background
      (SNR) and replicate count n, where does eta's confidence interval become
      finite and narrow (< 3x)?  FIM map + profile-likelihood verification.
  (C) World-C model-selection power -- can the three partial/variable perturbation
      arms (EV depletion, cargo neutralisation, receptor blockade) recover the true
      world (delivery / surface / mixed), as a function of knockdown efficiency & n?

Pre-registered go/no-go (docs/P2_WP1_scoping_brief.md):
  GO  : an ACHIEVABLE eta-reporter precision (CV & n in the real range) gives
        eta CI factor < 3x  AND world-C selection accuracy >= 80% at achievable
        knockdown efficiency.
  NO-GO/REDESIGN : otherwise -- reported honestly, naming what must change.

Outputs: results/p2_design/{design_report.json, required_precision.png}
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from hdt_phase1.vesicle_model import FixedConstants  # noqa: E402
from hdt_phase1.experiment_design import (  # noqa: E402
    Design, AssaySpec, PNAMES, observables,
    fisher_information, eta_ci_factor_from_fim,
    world_response_vector, ARMS,
)

rng = np.random.default_rng(20261212)

# Regime with negligible recipient depletion -> clean product degeneracy (as Phase 1).
K = FixedConstants(kclear=50.0)

# A "mixed" true world: delivery and surface both present and comparable, so that
# separating eta from gsurf is a genuine, non-trivial test.
#   X_ss = eta*c*kup*E/kdeg ,  S_ss = gsurf*kup*E .  Choose gsurf so S ~ X.
TRUE = {"q": 1.0e2, "c": 1.0e1, "kup": 1.0e-3, "eta": 1.0e-1, "gsurf": 0.0}
# set gsurf so surface ~ delivery at truth
_o = observables({**TRUE, "gsurf": 1.0}, K)
# delivered X at truth:
_Xtrue = observables(TRUE, K)["X_eta"]
# surface per unit gsurf:
_S_per_g = observables({**TRUE, "gsurf": 1.0}, K)["X_eta"]  # placeholder, recompute below
# compute surface contribution explicitly
from hdt_phase1.vesicle_model import surface_signal, delivered_cargo  # noqa: E402
_S_per_g = surface_signal({**TRUE, "gsurf": 1.0}, K)
TRUE["gsurf"] = float(_Xtrue / _S_per_g)   # -> surface == delivery at truth
assert abs(surface_signal(TRUE, K) - delivered_cargo(TRUE, K)) < 1e-9

CHI95 = 1.92  # 0.5 * chi2_{1,0.95}


# ---------------------------------------------------------------------------
# Profile likelihood for eta in the full 5-parameter model, with a given design.
# Uses EXPECTED data (noise-free model at truth) so the CI width is the
# design's expected uncertainty (deterministic, reproducible).
# ---------------------------------------------------------------------------
def _included(design: Design):
    return [nm for nm in ["readout", "E", "c", "kup", "X_eta"]
            if getattr(design, nm).include]


def _data_and_sigma(design: Design):
    names = _included(design)
    o = observables(TRUE, K)
    data = np.array([o[nm] for nm in names])
    sig = np.array([design.sigma_log(nm) for nm in names])
    return names, data, sig


def _coords_to_p(coord):
    # coord = [ln q, ln c, ln kup, ln eta, gsurf]
    return {"q": np.exp(coord[0]), "c": np.exp(coord[1]), "kup": np.exp(coord[2]),
            "eta": np.exp(coord[3]), "gsurf": coord[4]}


def _nll(coord, names, data, sig):
    p = _coords_to_p(coord)
    o = observables(p, K)
    model = np.array([o[nm] for nm in names])
    r = (np.log(np.maximum(model, 1e-300)) - np.log(np.maximum(data, 1e-300))) / sig
    return 0.5 * float(r @ r)


def _truth_coord():
    return np.array([np.log(TRUE["q"]), np.log(TRUE["c"]), np.log(TRUE["kup"]),
                     np.log(TRUE["eta"]), TRUE["gsurf"]])


def profile_eta_ci_factor(design: Design):
    """Return multiplicative 95% CI factor on eta via profile likelihood (expected data)."""
    names, data, sig = _data_and_sigma(design)
    c0 = _truth_coord()
    # at expected data the global min is at truth with nll=0
    span = np.log(10 ** 3)
    grid = c0[3] + np.linspace(-span, span, 61)
    prof = []
    others = [0, 1, 2, 4]
    for g in grid:
        def c2(xfree):
            coord = np.empty(5)
            coord[3] = g
            coord[others] = xfree
            return _nll(coord, names, data, sig)
        r = minimize(c2, c0[others], method="Nelder-Mead",
                     options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 40000})
        prof.append(r.fun)
    prof = np.array(prof)
    prof -= prof.min()
    # CI = range of eta where prof <= CHI95
    below = grid[prof <= CHI95]
    if below.size == 0:
        return np.inf
    lo, hi = below.min(), below.max()
    # if CI hits the grid edge it is effectively unbounded
    if (grid[0] + 1e-9 >= lo) or (grid[-1] - 1e-9 <= hi):
        return np.inf
    return float(np.exp(hi - lo))


# ---------------------------------------------------------------------------
# (A) readout-only null  and  (B) required-precision frontier
# ---------------------------------------------------------------------------
def full_design(eta_cv, eta_snr, eta_n, other_cv=0.10, other_n=3):
    return Design(
        readout=AssaySpec(True, other_cv, other_n),
        E=AssaySpec(True, other_cv, other_n),
        c=AssaySpec(True, other_cv, other_n),
        kup=AssaySpec(True, other_cv, other_n),
        X_eta=AssaySpec(True, eta_cv, eta_n),
        eta_snr=eta_snr,
    )


def run_identifiability():
    out = {}

    # (A) readout only -> eta must be non-identifiable (CI = inf)
    d_ro = Design(readout=AssaySpec(True, 0.10, 3),
                  E=AssaySpec(False), c=AssaySpec(False),
                  kup=AssaySpec(False), X_eta=AssaySpec(False))
    FIM_ro, _ = fisher_information(TRUE, K, d_ro)
    out["readout_only_eta_ci_factor_fim"] = eta_ci_factor_from_fim(FIM_ro)
    out["readout_only_eta_ci_factor_profile"] = profile_eta_ci_factor(d_ro)

    # readout + E + c + kup but NO eta reporter -> still unidentifiable (the wall)
    d_no_eta = full_design(0.1, 10, 3)
    d_no_eta.X_eta.include = False
    FIM_ne, _ = fisher_information(TRUE, K, d_no_eta)
    out["no_eta_reporter_eta_ci_factor_fim"] = eta_ci_factor_from_fim(FIM_ne)
    out["no_eta_reporter_eta_ci_factor_profile"] = profile_eta_ci_factor(d_no_eta)

    # (B) frontier over eta CV and SNR at n=3 (FIM map)
    cv_grid = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70])
    snr_grid = np.array([0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    frontier = np.zeros((len(cv_grid), len(snr_grid)))
    for i, cv in enumerate(cv_grid):
        for j, snr in enumerate(snr_grid):
            FIM, _ = fisher_information(TRUE, K, full_design(cv, snr, 3))
            frontier[i, j] = eta_ci_factor_from_fim(FIM)
    out["frontier"] = {"cv_grid": cv_grid.tolist(), "snr_grid": snr_grid.tolist(),
                       "eta_ci_factor": frontier.tolist(), "n_rep": 3}

    # replicate sweep at a plausible mid reporter (cv=0.3, snr=3 -- near-background-ish)
    n_grid = np.array([1, 3, 5, 10, 20, 50])
    ci_by_n = []
    for n in n_grid:
        FIM, _ = fisher_information(TRUE, K, full_design(0.30, 3.0, int(n)))
        ci_by_n.append(eta_ci_factor_from_fim(FIM))
    out["replicate_sweep"] = {"cv": 0.30, "snr": 3.0, "n_grid": n_grid.tolist(),
                              "eta_ci_factor": ci_by_n}

    # profile-likelihood verification at three representative points
    verify = {}
    for tag, (cv, snr, n) in {
        "clean_reporter": (0.10, 30.0, 3),
        "mid_reporter": (0.30, 3.0, 10),
        "near_background": (0.50, 0.3, 10),
    }.items():
        d = full_design(cv, snr, n)
        FIM, _ = fisher_information(TRUE, K, d)
        verify[tag] = {
            "cv": cv, "snr": snr, "n": n,
            "eta_ci_factor_fim": eta_ci_factor_from_fim(FIM),
            "eta_ci_factor_profile": profile_eta_ci_factor(d),
        }
    out["profile_verification"] = verify
    return out, cv_grid, snr_grid, frontier


# ---------------------------------------------------------------------------
# (C) world-C model-selection power -- HONEST version.
#
# The perturbation efficiency is NOT known and is variable, and a given replicate
# can essentially fail (research C: GW4869/Rab27a partial, cell-type dependent,
# sometimes null). So we do NOT fit candidate models with the true efficiency
# (that would cheat). Instead we classify the world by WHICH arm shows a
# statistically significant drop vs baseline -- which is exactly what is robustly
# identifiable regardless of the (unknown) efficiency:
#   delivery world : cargo-neutralisation drops the response, receptor-block does not
#   surface world  : receptor-block drops it, cargo-neutralisation does not
#   mixed world    : both drop
# Exact mixed composition (fD) is NOT identifiable without knowing a,b -- stated.
# ---------------------------------------------------------------------------
def draw_eff(mean_eff: float, p_null: float) -> float:
    """Per-replicate ACTUAL knockdown efficiency: variable, occasionally failed."""
    if rng.random() < p_null:
        return float(np.clip(rng.uniform(0.0, 0.10), 0, 0.98))   # essentially failed
    return float(np.clip(rng.normal(mean_eff, 0.25), 0.0, 0.98))  # variable around nominal


def _sig_drop(base_reps: np.ndarray, arm_reps: np.ndarray) -> bool:
    """Welch one-sided test in log space: is arm mean < baseline mean?"""
    lb = np.log(np.maximum(base_reps, 1e-9))
    la = np.log(np.maximum(arm_reps, 1e-9))
    nb, na = len(lb), len(la)
    vb, va = lb.var(ddof=1) if nb > 1 else 1e-6, la.var(ddof=1) if na > 1 else 1e-6
    se = np.sqrt(vb / nb + va / na) + 1e-12
    t = (lb.mean() - la.mean()) / se
    return bool(t > 1.96)   # ~one-sided 97.5% -> drop detected


def classify_world(drop_cargo: bool, drop_recep: bool) -> str:
    if drop_cargo and not drop_recep:
        return "delivery"
    if drop_recep and not drop_cargo:
        return "surface"
    if drop_cargo and drop_recep:
        return "mixed"
    return "inconclusive"


def world_c_power():
    arm_cv = 0.15          # readout measurement CV per arm per replicate
    n_trials = 400
    true_worlds = {"delivery": (1.0, 0.0), "surface": (0.0, 1.0), "mixed": (0.5, 0.5)}
    eff_grid = [0.3, 0.5, 0.7, 0.9]   # NOMINAL mean knockdown efficiency
    n_grid = [3, 5, 10, 20]
    p_null = 0.15                      # prob a replicate's knockdown fails (research C)

    results = {}
    for eff in eff_grid:
        for n in n_grid:
            acc = {}
            for wname, (fD, fS) in true_worlds.items():
                correct = 0
                for _ in range(n_trials):
                    base_r, cargo_r, recep_r = [], [], []
                    for _rep in range(n):
                        d, a, b = draw_eff(eff, p_null), draw_eff(eff, p_null), draw_eff(eff, p_null)
                        base = fD + fS
                        cargo = (1 - a) * fD + fS
                        recep = fD + (1 - b) * fS
                        noise = np.exp(rng.normal(0, arm_cv, size=3))
                        base_r.append(base * noise[0])
                        cargo_r.append(cargo * noise[1])
                        recep_r.append(recep * noise[2])
                    dc = _sig_drop(np.array(base_r), np.array(cargo_r))
                    dr = _sig_drop(np.array(base_r), np.array(recep_r))
                    if classify_world(dc, dr) == wname:
                        correct += 1
                acc[wname] = correct / n_trials
            results[f"eff{eff}_n{n}"] = {"efficiency": eff, "n": n,
                                          "accuracy": acc,
                                          "mean_accuracy": float(np.mean(list(acc.values())))}
    return {"arm_cv": arm_cv, "n_trials": n_trials, "p_null": p_null,
            "note": "efficiency unknown & variable; classify by which arm drops",
            "grid": results}


# ---------------------------------------------------------------------------
def main():
    ident, cv_grid, snr_grid, frontier = run_identifiability()
    worldc = world_c_power()

    # ---- pre-registered go/no-go evaluation --------------------------------
    # achievable range: cv <= 0.30, n <= 20, snr >= 3  (research B/C realistic-ish)
    # scan frontier for an achievable GO cell (cv<=0.3, snr>=3), ci<3
    go_ident = False
    go_cells = []
    for i, cv in enumerate(cv_grid):
        for j, snr in enumerate(snr_grid):
            if cv <= 0.30 and snr >= 3.0 and frontier[i, j] < 3.0:
                go_ident = True
                go_cells.append({"cv": float(cv), "snr": float(snr),
                                 "eta_ci_factor": float(frontier[i, j])})
    # world-C: achievable if some eff<=0.7, n<=20 gives mean accuracy>=0.8
    go_worldc = False
    worldc_go_cells = []
    for key, v in worldc["grid"].items():
        if v["efficiency"] <= 0.7 and v["n"] <= 20 and v["mean_accuracy"] >= 0.80:
            go_worldc = True
            worldc_go_cells.append(v)

    verdict = {
        "identifiability_GO": go_ident,
        "identifiability_go_cells_(cv<=0.3,snr>=3,ci<3x)": go_cells,
        "world_c_GO": go_worldc,
        "world_c_go_cells_(eff<=0.7,n<=20,acc>=0.8)": worldc_go_cells,
        "overall": "GO" if (go_ident and go_worldc) else "NO-GO / REDESIGN",
    }

    report = {
        "true_world": TRUE,
        "note": "surface set equal to delivery at truth (hard separation case)",
        "identifiability": ident,
        "world_c": worldc,
        "verdict": verdict,
    }
    os.makedirs(os.path.join(ROOT, "results", "p2_design"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "p2_design", "design_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=lambda o: None if o == np.inf else o)

    # ---- figure ------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))

    # panel 1: required-precision frontier (eta CI factor heatmap)
    M = np.array(frontier)
    Mcap = np.where(np.isfinite(M), np.minimum(M, 100.0), 100.0)
    im = ax[0].imshow(np.log10(Mcap), origin="lower", aspect="auto", cmap="RdYlGn_r",
                      vmin=0, vmax=2)
    ax[0].set_xticks(range(len(snr_grid)))
    ax[0].set_xticklabels([f"{s:g}" for s in snr_grid])
    ax[0].set_yticks(range(len(cv_grid)))
    ax[0].set_yticklabels([f"{c:g}" for c in cv_grid])
    ax[0].set_xlabel("eta-reporter signal-to-background (SNR)")
    ax[0].set_ylabel("eta-reporter CV (per measurement)")
    ax[0].set_title("Required precision: eta 95% CI factor\n(green = resolvable <3x; n=3 reps)")
    # mark GO cells
    for i, cv in enumerate(cv_grid):
        for j, snr in enumerate(snr_grid):
            val = M[i, j]
            txt = "∞" if not np.isfinite(val) else (f"{val:.1f}" if val < 100 else ">100")
            ax[0].text(j, i, txt, ha="center", va="center", fontsize=7,
                       color="black")
    cbar = fig.colorbar(im, ax=ax[0]); cbar.set_label("log10(eta CI factor)")

    # panel 2: world-C mean accuracy vs efficiency, lines per n
    effs = sorted({v["efficiency"] for v in worldc["grid"].values()})
    ns = sorted({v["n"] for v in worldc["grid"].values()})
    for n in ns:
        ys = []
        for eff in effs:
            key = f"eff{eff}_n{n}"
            ys.append(worldc["grid"][key]["mean_accuracy"])
        ax[1].plot(effs, ys, marker="o", label=f"n={n}")
    ax[1].axhline(0.80, ls="--", color="k", lw=1)
    ax[1].text(effs[0], 0.81, "80% target", fontsize=8)
    ax[1].set_xlabel("perturbation knockdown efficiency (all arms)")
    ax[1].set_ylabel("mean world-selection accuracy")
    ax[1].set_title("World-C discrimination power\n(delivery / surface / mixed)")
    ax[1].set_ylim(0.3, 1.02)
    ax[1].legend(fontsize=9, title="replicates")

    fig.suptitle("Phase-2 in-silico experiment design: can the shopping list resolve the wall?",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    figpath = os.path.join(ROOT, "results", "p2_design", "required_precision.png")
    fig.savefig(figpath, dpi=150, bbox_inches="tight")

    # ---- console -----------------------------------------------------------
    print("=== (A) the wall (baselines) ===")
    print(f"  readout only            : eta CI factor = "
          f"{ident['readout_only_eta_ci_factor_profile']}")
    print(f"  +E+c+kup, NO eta reporter: eta CI factor = "
          f"{ident['no_eta_reporter_eta_ci_factor_profile']}")
    print("=== (B) profile-vs-FIM verification ===")
    for tag, v in ident["profile_verification"].items():
        print(f"  {tag:16s} cv={v['cv']} snr={v['snr']} n={v['n']}: "
              f"FIM={v['eta_ci_factor_fim']}  profile={v['eta_ci_factor_profile']}")
    print("=== (C) world-C power (mean accuracy) ===")
    for key, v in worldc["grid"].items():
        print(f"  {key:12s} eff={v['efficiency']} n={v['n']:2d}: "
              f"mean_acc={v['mean_accuracy']:.2f}  {v['accuracy']}")
    print("=== VERDICT ===")
    print(f"  identifiability GO: {verdict['identifiability_GO']}")
    print(f"  world-C GO        : {verdict['world_c_GO']}")
    print(f"  OVERALL           : {verdict['overall']}")
    print(f"\nwrote {figpath}")


if __name__ == "__main__":
    main()
