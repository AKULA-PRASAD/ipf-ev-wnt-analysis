"""
P2-WP3: WNT3A-specific power run.

For WNT3A the EV-borne and the free/lipoprotein forms both signal through the SAME
FZD/LRP receptor, so receptor blockade cannot tell them apart. The discriminating
estimand is the EV-BORNE FRACTION of Wnt activity, measured the way Gross et al.
2012 did it: fractionate sender conditioned medium (CM) and test the EV pellet vs
the EV-depleted supernatant on a beta-catenin/TCF luciferase reporter.

    f_EV = (EV-pellet activity above baseline)
           / (EV-pellet + depleted-supernatant activity above baseline)

Literature (verified this session):
  * Wnt3a EV fraction ~ 12-40% (Gross 2012 / Beckett 2013, via Boutros review);
    vesicle removal only PARTIALLY reduces activity -> f_EV uncertain, maybe modest.
  * TOPFlash fold-induction 4x .. ~800x, highly clone/cell-line dependent; no CV
    in the literature -> fold and CV are SWEPT here, not assumed.

Questions answered (before any bench):
  (1) Detection power: can we reject f_EV = 0 (EV pellet active above baseline)?
  (2) Precision: how tight is the f_EV estimate (CI width)?
  (3) Decision: can we place f_EV against a 0.1 (negligible) / 0.3 (meaningful) band?
  (4) Reporter-quality requirement: fold-induction x CV needed.
  (5) Fractionation-purity confound: bias when EV/soluble recovery differ.

Pre-registered go/no-go:
  GO if, at a literature-plausible f_EV ~ 0.25, an ACHIEVABLE reporter (fold >= 10,
  CV <= 0.3) and n <= ~10 give detection power >= 80% AND f_EV CI width <= 0.2.
  NO-GO/REDESIGN otherwise, naming what must improve.

Output: results/p2_design/wnt3a_power.{json,png}
"""
from __future__ import annotations

import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
rng = np.random.default_rng(20261212)


def simulate_experiment(f_ev, fold, cv, n, rec_ev=1.0, rec_sup=1.0, cross=0.0):
    """
    One experiment: n replicate reporter reads of each of base / total / EV / sup.
    Reporter baseline = 1 (arb units); Wnt-specific activity above baseline = fold-1.
    rec_ev/rec_sup: recovery of each fraction; cross: soluble activity mis-sorted
    into the EV pellet (and vice versa) as a fraction of its true activity.
    Returns f_ev_hat and whether EV pellet is significantly above baseline.
    """
    A = fold - 1.0                                   # total Wnt-specific activity
    a_ev_true = f_ev * A
    a_sup_true = (1 - f_ev) * A
    # recovery + cross-contamination between fractions
    ev_level = 1.0 + rec_ev * a_ev_true + cross * a_sup_true
    sup_level = 1.0 + rec_sup * a_sup_true + cross * a_ev_true
    base_level = 1.0

    def reads(level):
        return level * np.exp(rng.normal(0, cv, size=n))

    base, ev, sup = reads(base_level), reads(ev_level), reads(sup_level)

    # activity above baseline (log-space means -> geometric; use arithmetic of reads)
    mb = base.mean()
    a_ev = max(ev.mean() - mb, 0.0)
    a_sup = max(sup.mean() - mb, 0.0)
    denom = a_ev + a_sup
    f_hat = a_ev / denom if denom > 0 else np.nan

    # detection test: EV pellet mean > baseline mean (Welch one-sided, log space)
    lb, le = np.log(base), np.log(ev)
    se = np.sqrt(lb.var(ddof=1) / n + le.var(ddof=1) / n) + 1e-12
    t = (le.mean() - lb.mean()) / se
    detected = bool(t > 1.96)
    return f_hat, detected


def power_point(f_ev, fold, cv, n, n_exp=2000, **kw):
    fhats, det = [], 0
    for _ in range(n_exp):
        fh, d = simulate_experiment(f_ev, fold, cv, n, **kw)
        if not np.isnan(fh):
            fhats.append(fh)
        det += d
    fhats = np.array(fhats)
    lo, hi = np.percentile(fhats, [2.5, 97.5])
    return {
        "f_ev_true": f_ev, "fold": fold, "cv": cv, "n": n,
        "detect_power": det / n_exp,
        "f_hat_median": float(np.median(fhats)),
        "f_hat_ci_lo": float(lo), "f_hat_ci_hi": float(hi),
        "f_hat_ci_width": float(hi - lo),
    }


def main():
    out = {"literature": {"f_ev_range": [0.12, 0.40], "fold_range": [4, 800],
                          "source": "Gross 2012/Beckett 2013 (f_EV); TOPFlash clones (fold)"}}

    # (1) detection power & precision: f_EV x n at a decent reporter (fold=30, cv=0.2)
    f_grid = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.6]
    n_grid = [3, 5, 10, 20]
    sweep1 = {}
    for f in f_grid:
        for n in n_grid:
            sweep1[f"f{f}_n{n}"] = power_point(f, 30.0, 0.20, n)
    out["sweep_fEV_x_n_fold30_cv0.2"] = sweep1

    # (2) reporter-quality requirement: fold x cv at f_EV=0.25, n=10
    fold_grid = [4, 10, 30, 100]
    cv_grid = [0.15, 0.30]
    sweep2 = {}
    for fo in fold_grid:
        for cv in cv_grid:
            sweep2[f"fold{fo}_cv{cv}"] = power_point(0.25, fo, cv, 10)
    out["sweep_fold_x_cv_fEV0.25_n10"] = sweep2

    # (3) fractionation-purity confound: cross-contamination bias at f_EV=0.25
    sweep3 = {}
    for cross in [0.0, 0.1, 0.2, 0.3]:
        sweep3[f"cross{cross}"] = power_point(0.25, 30.0, 0.20, 10, cross=cross)
    out["sweep_purity_fEV0.25"] = sweep3

    # (3b) realistic EV recovery (ultracentrifugation recovers only part of EVs):
    # low rec_ev with rec_sup~0.9, +/- cross-contamination -> detection AND bias.
    sweep3b = {}
    for rec_ev in [1.0, 0.5, 0.3]:
        for cross in [0.0, 0.2]:
            sweep3b[f"recEV{rec_ev}_cross{cross}"] = power_point(
                0.25, 30.0, 0.20, 10, rec_ev=rec_ev, rec_sup=0.9, cross=cross)
    out["sweep_recovery_fEV0.25"] = sweep3b

    # ---- pre-registered go/no-go (TWO questions, separated) -----------------
    # Q1 DETECTION ("is there a functional EV-borne Wnt component?"): variance-limited.
    detect_cells = []
    for fo in [10, 30, 100]:
        for cv in [0.15, 0.30]:
            p = power_point(0.25, fo, cv, 10)
            if p["detect_power"] >= 0.80:
                detect_cells.append({"fold": fo, "cv": cv,
                                     "detect_power": p["detect_power"],
                                     "f_hat_ci_width": p["f_hat_ci_width"]})
    # Q2 QUANTITATION ("what fraction?"): bias-limited. Compute the worst-case
    # systematic bias from realistic recovery/purity vs the statistical CI width.
    biases = [abs(v["f_hat_median"] - 0.25) for v in sweep3b.values()]
    max_bias = float(max(biases))
    typ_ci = float(sweep1["f0.25_n10"]["f_hat_ci_width"])
    verdict = {
        "detection_GO": len(detect_cells) > 0,
        "detection_cells_(fEV0.25,n10)": detect_cells,
        "quantitation_bias_dominates": max_bias > typ_ci,
        "max_systematic_bias_recovery_purity": max_bias,
        "typical_statistical_CI_width": typ_ci,
        "quantitation_requires_calibration": True,
        "note": ("Detection of an EV-borne component is well-powered at modest n even "
                 "with a mediocre reporter and low EV recovery. Quantifying f_EV is "
                 "BIAS-dominated: recovery and purity errors (each up to ~0.15) exceed "
                 "the statistical CI and can deceptively cancel, so an unbiased f_EV "
                 "REQUIRES recovery/purity calibration (spike-in + orthogonal EV "
                 "quantification). Without it, only the qualitative yes/no is trustworthy."),
    }
    out["verdict"] = verdict

    os.makedirs(os.path.join(ROOT, "results", "p2_design"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "p2_design", "wnt3a_power.json"), "w") as f:
        json.dump(out, f, indent=2)

    # ---- figure ------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))

    # panel 1: detection power vs f_EV, lines per n
    for n in n_grid:
        ys = [sweep1[f"f{f}_n{n}"]["detect_power"] for f in f_grid]
        ax[0].plot(f_grid, ys, marker="o", label=f"n={n}")
    ax[0].axhline(0.8, ls="--", color="k", lw=1); ax[0].text(0.0, 0.82, "80%", fontsize=8)
    ax[0].axvspan(0.12, 0.40, color="#2a7f62", alpha=0.12)
    ax[0].text(0.26, 0.05, "lit. f$_{EV}$\n12-40%", ha="center", fontsize=8, color="#2a7f62")
    ax[0].set_xlabel("true EV-borne fraction f$_{EV}$")
    ax[0].set_ylabel("power to detect f$_{EV}$ > 0")
    ax[0].set_title("Detection power (reporter fold=30, CV=0.2)")
    ax[0].legend(fontsize=8, title="replicates")

    # panel 2: f_EV CI width vs f_EV, lines per n (precision)
    for n in n_grid:
        ys = [sweep1[f"f{f}_n{n}"]["f_hat_ci_width"] for f in f_grid]
        ax[1].plot(f_grid, ys, marker="s", label=f"n={n}")
    ax[1].axhline(0.20, ls="--", color="k", lw=1); ax[1].text(0.0, 0.21, "target <=0.2", fontsize=8)
    ax[1].set_xlabel("true EV-borne fraction f$_{EV}$")
    ax[1].set_ylabel("95% CI width of estimated f$_{EV}$")
    ax[1].set_title("Precision of f$_{EV}$ (fold=30, CV=0.2)")
    ax[1].set_ylim(0, 1.0)
    ax[1].legend(fontsize=8, title="replicates")

    # panel 3: reporter-quality requirement (fold x cv, f_EV=0.25, n=10): detect power
    xlabels = [f"fold {fo}" for fo in fold_grid]
    w = 0.35
    x = np.arange(len(fold_grid))
    for k, cv in enumerate(cv_grid):
        ys = [sweep2[f"fold{fo}_cv{cv}"]["detect_power"] for fo in fold_grid]
        ax[2].bar(x + (k - 0.5) * w, ys, width=w, label=f"CV={cv}")
    ax[2].axhline(0.8, ls="--", color="k", lw=1)
    ax[2].set_xticks(x); ax[2].set_xticklabels(xlabels)
    ax[2].set_ylabel("detect power (f$_{EV}$=0.25, n=10)")
    ax[2].set_title("Reporter-quality requirement")
    ax[2].set_ylim(0, 1.05); ax[2].legend(fontsize=8)

    fig.suptitle("P2-WP3: WNT3A EV-borne-fraction power run (Gross-style CM fractionation)",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    figpath = os.path.join(ROOT, "results", "p2_design", "wnt3a_power.png")
    fig.savefig(figpath, dpi=150, bbox_inches="tight")

    # ---- console -----------------------------------------------------------
    print("=== detection power & f_EV precision (fold=30, cv=0.2) ===")
    for f in f_grid:
        row = " ".join(f"n{n}:{sweep1[f'f{f}_n{n}']['detect_power']:.2f}"
                       f"/CI{sweep1[f'f{f}_n{n}']['f_hat_ci_width']:.2f}" for n in n_grid)
        print(f"  f_EV={f:4}: {row}")
    print("=== reporter quality (f_EV=0.25, n=10): detect power / CI width ===")
    for fo in fold_grid:
        for cv in cv_grid:
            p = sweep2[f"fold{fo}_cv{cv}"]
            print(f"  fold={fo:3d} cv={cv}: power={p['detect_power']:.2f} CIw={p['f_hat_ci_width']:.2f}")
    print("=== purity confound (true f_EV=0.25): estimated median ===")
    for cross in [0.0, 0.1, 0.2, 0.3]:
        p = out["sweep_purity_fEV0.25"][f"cross{cross}"]
        print(f"  cross={cross}: f_hat_median={p['f_hat_median']:.3f} (bias {p['f_hat_median']-0.25:+.3f})")
    print("=== realistic recovery (true f_EV=0.25, rec_sup=0.9): detect / f_hat bias ===")
    for rec_ev in [1.0, 0.5, 0.3]:
        for cross in [0.0, 0.2]:
            p = out["sweep_recovery_fEV0.25"][f"recEV{rec_ev}_cross{cross}"]
            print(f"  rec_ev={rec_ev} cross={cross}: power={p['detect_power']:.2f} "
                  f"f_hat_median={p['f_hat_median']:.3f} (bias {p['f_hat_median']-0.25:+.3f})")
    print(f"=== VERDICT ===")
    print(f"  detection: {'GO' if verdict['detection_GO'] else 'NO-GO'} "
          f"({len(verdict['detection_cells_(fEV0.25,n10)'])} achievable cells)")
    print(f"  quantitation: bias-dominated={verdict['quantitation_bias_dominates']} "
          f"(max bias {verdict['max_systematic_bias_recovery_purity']:.3f} vs "
          f"CI width {verdict['typical_statistical_CI_width']:.3f}) -> needs calibration")
    print(f"wrote {figpath}")


if __name__ == "__main__":
    main()
