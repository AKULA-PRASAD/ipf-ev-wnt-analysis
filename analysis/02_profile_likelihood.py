"""
Profile-likelihood confirmation of the structural result, on simulated data.

Structural identifiability says the degeneracy is exact for perfect data. This
script shows it *bites in practice*: even with dense, low-noise observations of
the recipient readout time course, the individual delivery factors are not
estimable, while their product is estimated sharply. Then it shows that adding
one synthetic assay (a direct EV-release / cargo / uptake / delivery
measurement) collapses one degenerate direction -- the quantitative basis for
the wet-lab shopping list.

We use the regime kup*Nr << kclear (recipient uptake does not deplete the EV
pool), where the degeneracy is exact, so the demonstration is crisp. Outside
that regime kup becomes *weakly* identifiable from depletion, which only
strengthens the argument for measuring it directly.

Output: results/figures/profile_likelihood.png
        results/profile_likelihood.json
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

from hdt_phase1.vesicle_model import FixedConstants, readout_panel  # noqa: E402

rng = np.random.default_rng(20261212)

# regime with negligible recipient depletion -> exact product degeneracy
K = FixedConstants(kclear=50.0)

TRUE = {"q": 1.0e2, "c": 1.0e1, "kup": 1.0e-3, "eta": 1.0e-1, "gsurf": 0.0}
PNAMES = ["q", "c", "kup", "eta"]
LOGTRUE = np.array([np.log(TRUE[p]) for p in PNAMES])

# experimental panel: a donor-dose titration (12 loadings over 2 decades)
ND_GRID = np.logspace(2, 4, 12)         # 10^2 .. 10^4 donor cells
SIGMA_LOG = 0.05                         # 5% multiplicative noise -- near-perfect


def model_logy(logp):
    p = dict(TRUE)
    for name, lv in zip(PNAMES, logp):
        p[name] = float(np.exp(lv))
    y = readout_panel(p, K, ND_GRID)
    return np.log(np.maximum(y, 1e-300))


# ---- synthetic data ----------------------------------------------------------
Y_CLEAN = model_logy(LOGTRUE)
Y_OBS = Y_CLEAN + rng.normal(0.0, SIGMA_LOG, size=Y_CLEAN.shape)


def cost(logp, extra_assay=None):
    """Negative log-likelihood (up to constant). extra_assay pins one param."""
    r = (model_logy(logp) - Y_OBS) / SIGMA_LOG
    nll = 0.5 * float(r @ r)
    if extra_assay is not None:
        idx, log_meas, sig = extra_assay
        nll += 0.5 * ((logp[idx] - log_meas) / sig) ** 2
    return nll


def fit(extra_assay=None, x0=None):
    x0 = LOGTRUE.copy() if x0 is None else x0
    res = minimize(cost, x0, args=(extra_assay,), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000})
    return res


def profile_param(idx, grid, extra_assay=None):
    """Profile likelihood for parameter idx: fix it, optimise the rest."""
    free = [j for j in range(len(PNAMES)) if j != idx]
    out = []
    for g in grid:
        def c2(xfree):
            full = np.empty(len(PNAMES))
            full[idx] = g
            full[free] = xfree
            return cost(full, extra_assay)
        r = minimize(c2, LOGTRUE[free], method="Nelder-Mead",
                     options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000})
        out.append(r.fun)
    return np.array(out)


def profile_product(grid_logPi):
    """Profile for the lumped product Pi=q*c*kup*eta: fix Pi, free the rest."""
    # parametrise: free (c,kup,eta) logs; q set so product hits target
    out = []
    base = LOGTRUE.copy()
    for lp in grid_logPi:
        def c2(xfree):
            lc, lk, le = xfree
            lq = lp - (lc + lk + le)
            return cost(np.array([lq, lc, lk, le]))
        r = minimize(c2, base[1:], method="Nelder-Mead",
                     options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000})
        out.append(r.fun)
    return np.array(out)


def main():
    nll_min = fit().fun
    CHI95 = 1.92  # 0.5 * chi2_{1,0.95}

    # grids: +/- 2 decades (ln) around truth
    span = np.log(10 ** 2)
    grids = {p: LOGTRUE[i] + np.linspace(-span, span, 41) for i, p in enumerate(PNAMES)}

    report = {"nll_min": nll_min, "sigma_log": SIGMA_LOG, "n_conditions": len(ND_GRID),
              "regime": "kup*Nr << kclear (exact degeneracy)", "profiles": {}}

    # individual profiles (no extra assay)
    indiv = {}
    for i, p in enumerate(PNAMES):
        prof = profile_param(i, grids[p]) - nll_min
        indiv[p] = prof
        # is it flat? max drop across +/-2 decades
        report["profiles"][p] = {
            "max_delta_nll_over_4_decades": float(prof.max()),
            "identifiable_at_95pct": bool(prof.max() > CHI95),
        }

    # product profile
    logPi_true = LOGTRUE.sum()
    gridPi = logPi_true + np.linspace(-span, span, 41)
    profPi = profile_product(gridPi) - nll_min
    report["profiles"]["product_q*c*kup*eta"] = {
        "max_delta_nll_over_4_decades": float(profPi.max()),
        "identifiable_at_95pct": bool(profPi.max() > CHI95),
    }

    # q profile BEFORE vs AFTER adding an EV-release assay (10% precision)
    q_assay = (0, float(LOGTRUE[0]), np.log(1.10))
    nll_min_assay = fit(extra_assay=q_assay).fun
    profq_before = indiv["q"]
    profq_after = profile_param(0, grids["q"], extra_assay=q_assay) - nll_min_assay
    report["q_profile_after_EV_assay"] = {
        "max_delta_nll_over_4_decades": float(profq_after.max()),
        "identifiable_at_95pct": bool(profq_after.max() > CHI95),
    }

    # ---- figure --------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))

    colors = {"q": "#1b6ca8", "c": "#e07a5f", "kup": "#3d9970", "eta": "#8e44ad"}
    for p in PNAMES:
        ax[0].plot((grids[p] - LOGTRUE[PNAMES.index(p)]) / np.log(10),
                   indiv[p], label=p, color=colors[p], lw=2)
    ax[0].axhline(CHI95, ls="--", color="k", lw=1)
    ax[0].text(0.02, CHI95 + 0.1, "95% CI threshold", fontsize=8,
               transform=ax[0].get_yaxis_transform())
    ax[0].set_title("Individual factors: FLAT\n(not identifiable from readout)")
    ax[0].set_xlabel("log$_{10}$(parameter / truth)")
    ax[0].set_ylabel(r"$\Delta$ negative log-likelihood")
    ax[0].set_ylim(-0.2, 6)
    ax[0].legend(title="fixed factor", fontsize=9)

    ax[1].plot((gridPi - logPi_true) / np.log(10), profPi, color="#c0392b", lw=2.5)
    ax[1].axhline(CHI95, ls="--", color="k", lw=1)
    ax[1].set_title("Lumped product q·c·k$_{up}$·η: SHARP\n(identifiable)")
    ax[1].set_xlabel("log$_{10}$(product / truth)")
    ax[1].set_ylabel(r"$\Delta$ negative log-likelihood")
    ax[1].set_ylim(-0.2, 6)

    xq = (grids["q"] - LOGTRUE[0]) / np.log(10)
    ax[2].plot(xq, profq_before, color="#1b6ca8", lw=2, label="readout only (flat)")
    ax[2].plot(xq, profq_after, color="#1b6ca8", lw=2.5, ls="-.",
               label="+ EV-release assay (sharp)")
    ax[2].axhline(CHI95, ls="--", color="k", lw=1)
    ax[2].set_title("One assay collapses one direction\n(basis of the shopping list)")
    ax[2].set_xlabel("log$_{10}$(q / truth)")
    ax[2].set_ylabel(r"$\Delta$ negative log-likelihood")
    ax[2].set_ylim(-0.2, 6)
    ax[2].legend(fontsize=9)

    fig.suptitle("Phase 1 identifiability: vesicle-transfer parameters from recipient readout",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    figpath = os.path.join(ROOT, "results", "figures", "profile_likelihood.png")
    fig.savefig(figpath, dpi=150, bbox_inches="tight")

    with open(os.path.join(ROOT, "results", "profile_likelihood.json"), "w") as f:
        json.dump(report, f, indent=2)

    # ---- console summary -----------------------------------------------------
    print("Profile-likelihood summary (Delta NLL over +/-2 decades; >1.92 = identifiable at 95%)")
    for p in PNAMES:
        d = report["profiles"][p]["max_delta_nll_over_4_decades"]
        flag = "IDENTIFIABLE" if d > CHI95 else "flat / NOT identifiable"
        print(f"  {p:>5s}: dNLL={d:8.3f}   {flag}")
    dP = report["profiles"]["product_q*c*kup*eta"]["max_delta_nll_over_4_decades"]
    print(f"  product q*c*kup*eta: dNLL={dP:8.3f}   "
          f"{'IDENTIFIABLE' if dP > CHI95 else 'flat'}")
    dqa = report["q_profile_after_EV_assay"]["max_delta_nll_over_4_decades"]
    print(f"  q after EV-release assay: dNLL={dqa:8.3f}   "
          f"{'IDENTIFIABLE' if dqa > CHI95 else 'flat'}")
    print(f"\nwrote {figpath}")


if __name__ == "__main__":
    main()
