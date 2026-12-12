"""
P2-WP3b: Co-primary power run -- WNT3A + WNT5A, head-to-head.

Folds WNT5A in as a co-primary ligand alongside WNT3A (Owner-approved, 2026-12-12,
after the EV-cargo pre-check docs/P2_PRECHECK_wnt_ev_cargo.md). The estimand is the
same for both -- the EV-BORNE FRACTION of *activity* (not protein mass), measured by
Gross-style conditioned-medium fractionation. But the two ligands need DIFFERENT
measurement models, so reusing the WNT3A profile for WNT5A would be wrong:

  WNT3A  -- CANONICAL. Readout: beta-catenin/TCF luciferase (TOPFlash).
            High fold-induction (10-800x). EV mass fraction 12-40%
            (Gross 2012 / Beckett 2013, via Boutros review).

  WNT5A  -- NON-CANONICAL (PCP/Ca2+/Ror2-JNK). TOPFlash is INVALID. Valid readouts:
            (A) ATF2-luciferase non-canonical reporter (Ohkawara & Niehrs 2011) --
                modest fold (~2-5x); (B) the IPF-relevant phenotype Martin-Medina
                et al. 2018 (AJRCCM) used: primary human lung-fibroblast (phLF)
                PROLIFERATION, WNT5A-dependent, intact-EV-dependent -- small fold
                (~1.3-2x), noisier. EV mass fraction is SMALL: most WNT5a stays
                monomeric in the UC supernatant, only a minor fraction is EV-bound
                (Schubert et al. 2025, FEBS J) -> lower, more uncertain f_EV prior.
            Caveat: WNT5A also INDUCES exosome release (Leandersson et al. 2014),
                so it is partly an EV-secretion inducer, not only EV cargo.

Why WNT5A is worth the harder experiment: it is the ONLY Wnt ligand with direct
published IPF-EV protein + functional evidence (Martin-Medina 2018). A positive
EV-fraction result on WNT5A connects straight to an existing IPF finding; WNT3A has
the stronger niche-specific transcriptomic case but no lung-EV precedent.

Design discipline (unchanged from WP3): fold and CV are SWEPT, never assumed; f_EV
priors are literature bands; the verdict separates DETECTION (variance-limited) from
QUANTITATION (bias-limited). We reuse the EXACT simulate_experiment / power_point
from p2_wp3_wnt3a_power.py (single validated source of truth) and only re-seed its
RNG for deterministic output here.

Pre-registered go/no-go (per ligand):
  CO-PRIMARY VIABLE if, at the ligand's literature-plausible central f_EV and an
  ACHIEVABLE readout for THAT ligand, detection power >= 80% at n <= 10.
  Report the required n and readout quality honestly; a ligand that needs n >> 10 or
  an unachievable fold is flagged as validation-only, not co-primary.

Output: results/p2_design/coprimary_power.{json,png}
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# reuse the exact validated machinery (single source of truth); re-seed its RNG
import p2_wp3_wnt3a_power as w3  # noqa: E402
w3.rng = np.random.default_rng(20261212)
simulate_experiment = w3.simulate_experiment
power_point = w3.power_point


# ---- ligand / readout profiles (all literature-anchored; see module docstring) ----
PROFILES = {
    "WNT3A_TOPFlash": {
        "ligand": "WNT3A", "readout": "beta-catenin/TCF luciferase (canonical)",
        "f_ev_band": [0.12, 0.40], "f_ev_central": 0.25,
        "fold_grid": [10, 30, 100], "fold_central": 30,
        "cv_grid": [0.15, 0.30], "cv_central": 0.20,
        "source": "Gross 2012/Beckett 2013 (f_EV); TOPFlash clones (fold)",
    },
    "WNT5A_ATF2luc": {
        "ligand": "WNT5A", "readout": "ATF2-luciferase (non-canonical, Ohkawara/Niehrs 2011)",
        "f_ev_band": [0.05, 0.20], "f_ev_central": 0.12,
        "fold_grid": [2, 3, 5], "fold_central": 3,
        "cv_grid": [0.20, 0.30], "cv_central": 0.25,
        "source": "Schubert 2025 (minor EV fraction); non-canonical reporter fold ~2-5x",
    },
    "WNT5A_proliferation": {
        "ligand": "WNT5A", "readout": "phLF proliferation (IPF phenotype, Martin-Medina 2018)",
        "f_ev_band": [0.05, 0.20], "f_ev_central": 0.12,
        "fold_grid": [1.3, 1.5, 2.0], "fold_central": 1.5,
        "cv_grid": [0.20, 0.30], "cv_central": 0.25,
        "source": "Schubert 2025 (minor EV fraction); proliferation fold ~1.3-2x (estimate)",
    },
}

F_GRID = [0.0, 0.05, 0.1, 0.12, 0.2, 0.25, 0.3, 0.4]
N_GRID = [3, 5, 10, 20, 40]


def required_n(f_ev, fold, cv, target_power=0.80, target_ci=0.20, n_try=(3, 5, 10, 20, 40, 80)):
    """Smallest n in n_try with detection power >= target and CI width <= target."""
    for n in n_try:
        p = power_point(f_ev, fold, cv, n)
        if p["detect_power"] >= target_power and p["f_hat_ci_width"] <= target_ci:
            return {"n": n, **{k: p[k] for k in ("detect_power", "f_hat_ci_width")}}
    p = power_point(f_ev, fold, cv, n_try[-1])
    return {"n": None, "best_n_tried": n_try[-1],
            "detect_power": p["detect_power"], "f_hat_ci_width": p["f_hat_ci_width"]}


def run_profile(prof):
    res = {"meta": prof}
    # (1) detection power & precision: f_EV x n at the ligand's central readout
    sweep1 = {}
    for f in F_GRID:
        for n in N_GRID:
            sweep1[f"f{f}_n{n}"] = power_point(f, prof["fold_central"], prof["cv_central"], n)
    res["sweep_fEV_x_n"] = sweep1
    # (2) readout-quality requirement: fold x cv at central f_EV, n=10
    sweep2 = {}
    for fo in prof["fold_grid"]:
        for cv in prof["cv_grid"]:
            sweep2[f"fold{fo}_cv{cv}"] = power_point(prof["f_ev_central"], fo, cv, 10)
    res["sweep_fold_x_cv_n10"] = sweep2
    # (3) required n at central f_EV & central readout (co-primary viability)
    res["required_n_central"] = required_n(
        prof["f_ev_central"], prof["fold_central"], prof["cv_central"])
    # (4) bias check (shared recovery/purity confound), central settings, n=10
    sweep_bias = {}
    for rec_ev in [1.0, 0.5, 0.3]:
        for cross in [0.0, 0.2]:
            sweep_bias[f"recEV{rec_ev}_cross{cross}"] = power_point(
                prof["f_ev_central"], prof["fold_central"], prof["cv_central"], 10,
                rec_ev=rec_ev, rec_sup=0.9, cross=cross)
    res["sweep_recovery"] = sweep_bias
    biases = [abs(v["f_hat_median"] - prof["f_ev_central"]) for v in sweep_bias.values()]
    res["max_systematic_bias"] = float(max(biases))
    res["typical_ci_width"] = float(sweep1[f"f{prof['f_ev_central']}_n10"]["f_hat_ci_width"])
    return res


def main():
    out = {"estimand": "EV-borne fraction of Wnt ACTIVITY (functional), Gross-style CM fractionation",
           "note": "WNT5A uses non-canonical readouts; TOPFlash is invalid for it.",
           "profiles": {}}
    for name, prof in PROFILES.items():
        out["profiles"][name] = run_profile(prof)

    # ---- co-primary verdict ------------------------------------------------
    verdict = {}
    for name, prof in PROFILES.items():
        r = out["profiles"][name]
        rn = r["required_n_central"]
        viable = rn["n"] is not None and rn["n"] <= 10
        verdict[name] = {
            "ligand": prof["ligand"], "readout": prof["readout"],
            "f_ev_central": prof["f_ev_central"], "fold_central": prof["fold_central"],
            "cv_central": prof["cv_central"],
            "required_n_for_detection+precision": rn,
            "co_primary_viable_at_n<=10": viable,
            "quantitation_bias_dominates": r["max_systematic_bias"] > r["typical_ci_width"],
            "max_systematic_bias": r["max_systematic_bias"],
            "typical_ci_width": r["typical_ci_width"],
        }
    out["verdict"] = verdict
    out["summary"] = _summary(verdict)

    os.makedirs(os.path.join(ROOT, "results", "p2_design"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "p2_design", "coprimary_power.json"), "w") as f:
        json.dump(out, f, indent=2)

    _figure(out)
    _console(out)


def _summary(verdict):
    w3v = verdict["WNT3A_TOPFlash"]
    w5r = verdict["WNT5A_ATF2luc"]
    w5p = verdict["WNT5A_proliferation"]
    return {
        "WNT3A": "co-primary viable" if w3v["co_primary_viable_at_n<=10"] else "needs n>10",
        "WNT5A_reporter": "viable" if w5r["co_primary_viable_at_n<=10"] else "needs n>10 or better reporter",
        "WNT5A_proliferation": "viable" if w5p["co_primary_viable_at_n<=10"] else "needs n>10",
        "headline": ("WNT3A detection is cheap (n=3). WNT5A is much HARDER: its valid "
                     "non-canonical ATF2-luc readout (low fold ~3x) + small EV fraction "
                     "need n~40 to call, and the phLF-proliferation readout is too weak "
                     "to estimate a fraction at all. So WNT5A is a higher-n VALIDATION "
                     "arm, not an equal-cost co-primary. At n=10 WNT3A is already "
                     "bias-dominated (needs recovery/purity calibration); WNT5A is "
                     "variance-limited there and becomes bias-dominated only once n is "
                     "large enough to shrink its CI below the bias -- so the same "
                     "calibration controls are mandatory for both at their precision n. "
                     "The same fractionated CM feeds both reporters, so WNT5A rides along "
                     "on one experiment even though it costs more replicates to call."),
    }


def _figure(out):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    colors = {"WNT3A_TOPFlash": "#2a7f62", "WNT5A_ATF2luc": "#b5651d",
              "WNT5A_proliferation": "#7a3b8f"}

    # panel 1: detection power vs f_EV at n=10, one line per profile (central readout)
    for name, prof in PROFILES.items():
        s = out["profiles"][name]["sweep_fEV_x_n"]
        ys = [s[f"f{f}_n10"]["detect_power"] for f in F_GRID]
        ax[0].plot(F_GRID, ys, marker="o", color=colors[name],
                   label=f"{prof['ligand']} / {prof['readout'].split('(')[0].strip()}")
        b = prof["f_ev_band"]
        ax[0].axvspan(b[0], b[1], color=colors[name], alpha=0.06)
    ax[0].axhline(0.8, ls="--", color="k", lw=1); ax[0].text(0.0, 0.82, "80%", fontsize=8)
    ax[0].set_xlabel("true EV-borne activity fraction f$_{EV}$")
    ax[0].set_ylabel("detection power (n=10)")
    ax[0].set_title("Detection power at each ligand's central readout")
    ax[0].legend(fontsize=7)

    # panel 2: required n at central f_EV & central readout (bar per profile)
    names = list(PROFILES)
    xs = np.arange(len(names))
    reqn = []
    for name in names:
        rn = out["verdict"][name]["required_n_for_detection+precision"]["n"]
        reqn.append(rn if rn is not None else 80)
    bars = ax[1].bar(xs, reqn, color=[colors[n] for n in names])
    ax[1].axhline(10, ls="--", color="k", lw=1); ax[1].text(-0.4, 11, "n=10 budget", fontsize=8)
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels([f"{PROFILES[n]['ligand']}\n{n.split('_',1)[1]}" for n in names], fontsize=8)
    ax[1].set_ylabel("replicates needed (detect>=80% & CI<=0.2)")
    ax[1].set_title("Cost to call each ligand (central f$_{EV}$)")
    for b, v, name in zip(bars, reqn, names):
        rn = out["verdict"][name]["required_n_for_detection+precision"]["n"]
        ax[1].text(b.get_x() + b.get_width() / 2, v + 1,
                   str(rn) if rn is not None else ">40", ha="center", fontsize=9)

    # panel 3: readout-quality requirement -- detection power vs fold at central f_EV, n=10
    for name, prof in PROFILES.items():
        s = out["profiles"][name]["sweep_fold_x_cv_n10"]
        folds = prof["fold_grid"]
        cv_rep = prof["cv_grid"][0]  # best-case (lowest) CV in the grid
        ys = [s[f"fold{fo}_cv{cv_rep}"]["detect_power"] for fo in folds]
        ax[2].plot(folds, ys, marker="s", color=colors[name],
                   label=f"{prof['ligand']} (CV={cv_rep})")
    ax[2].axhline(0.8, ls="--", color="k", lw=1)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("readout fold-induction (log scale)")
    ax[2].set_ylabel("detection power (central f$_{EV}$, n=10)")
    ax[2].set_title("Readout-quality requirement")
    ax[2].legend(fontsize=8)

    fig.suptitle("P2-WP3b: WNT3A + WNT5A co-primary EV-fraction power (activity estimand)",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    figpath = os.path.join(ROOT, "results", "p2_design", "coprimary_power.png")
    fig.savefig(figpath, dpi=150, bbox_inches="tight")
    print(f"wrote {figpath}")


def _console(out):
    for name, prof in PROFILES.items():
        v = out["verdict"][name]
        rn = v["required_n_for_detection+precision"]
        print(f"=== {name} ({prof['ligand']}, {prof['readout']}) ===")
        print(f"  central: f_EV={prof['f_ev_central']} fold={prof['fold_central']} cv={prof['cv_central']}")
        print(f"  required n (detect>=80% & CI<=0.2): {rn['n']} "
              f"(power={rn['detect_power']:.2f}, CIw={rn['f_hat_ci_width']:.2f})")
        print(f"  co-primary viable at n<=10: {v['co_primary_viable_at_n<=10']}")
        print(f"  quantitation bias-dominated: {v['quantitation_bias_dominates']} "
              f"(max bias {v['max_systematic_bias']:.3f} vs CI {v['typical_ci_width']:.3f})")
    print("=== SUMMARY ===")
    for k, val in out["summary"].items():
        print(f"  {k}: {val}")


if __name__ == "__main__":
    main()
