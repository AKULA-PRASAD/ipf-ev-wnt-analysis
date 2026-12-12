"""
P2: LOCK + VALIDATE the EV-fraction analysis pipeline on simulated ground truth.

The pipeline (src/hdt_phase1/ev_fraction_pipeline.py) is pre-registered: it will be
applied unchanged to the real CM-fractionation data. Before locking it we must SHOW,
on data with KNOWN f_EV, that:

  (1) UNBIASEDNESS -- the recovery/purity-corrected estimator recovers the true f_EV
      where the naive (uncorrected) estimator is biased (the WP3 bias problem).
  (2) CALIBRATION-AWARE COVERAGE -- the bootstrap CI (which resamples calibration too)
      has ~95% coverage, whereas a CI that ignores calibration uncertainty under-covers.
  (3) ABSTENTION -- the QC gates fire exactly when they should: ill-conditioned
      calibration, recovery below floor, and failed purity all ABSTAIN; a clean case
      returns a call (calibrated abstention; falsify-first).

Nothing here touches real data. Output: results/p2_design/pipeline_validation.{json,png}
and it prints the locked pipeline fingerprint for the lock doc.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hdt_phase1.ev_fraction_pipeline import (  # noqa: E402
    CalibrationStandards, SampleReads, QCConfig, DecisionConfig,
    estimate_f_ev, f_ev_from_reads, naive_f_ev, recovery_matrix, bootstrap_ci,
    pipeline_fingerprint,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ---- simulated ground-truth data generator (mirrors the WP3 noise model) --------
def make_sample(f_ev, fold, rec_ev, rec_sup, c_se, c_es, cv, n, rng):
    A = fold - 1.0
    a_ev, a_sup = f_ev * A, (1 - f_ev) * A
    ev_level = 1.0 + rec_ev * a_ev + c_se * a_sup
    sup_level = 1.0 + rec_sup * a_sup + c_es * a_ev
    r = lambda lvl: lvl * np.exp(rng.normal(0, cv, size=n))  # noqa: E731
    return SampleReads(base=r(1.0), ev=r(ev_level), sup=r(sup_level))


def make_calibration(rec_ev, rec_sup, c_se, c_es, spike_fold, cv, n, rng):
    S = spike_fold - 1.0
    r = lambda lvl: lvl * np.exp(rng.normal(0, cv, size=n))  # noqa: E731
    return CalibrationStandards(
        ev_spike_input=r(1.0 + S), ev_spike_ev=r(1.0 + rec_ev * S),
        ev_spike_sup=r(1.0 + c_es * S), ev_spike_base=r(1.0),
        sup_spike_input=r(1.0 + S), sup_spike_sup=r(1.0 + rec_sup * S),
        sup_spike_ev=r(1.0 + c_se * S), sup_spike_base=r(1.0),
    )


# ---- (1) unbiasedness: corrected vs naive across recovery -----------------------
def experiment_bias(rng):
    f_true, fold, cv, n = 0.25, 30.0, 0.20, 6
    rec_sup, c_se, c_es, spike_fold = 0.9, 0.15, 0.10, 20.0
    rec_grid = [1.0, 0.7, 0.5, 0.3]
    rows = {}
    for rec_ev in rec_grid:
        naive, corr = [], []
        for _ in range(400):
            s = make_sample(f_true, fold, rec_ev, rec_sup, c_se, c_es, cv, n, rng)
            cal = make_calibration(rec_ev, rec_sup, c_se, c_es, spike_fold, cv, 6, rng)
            R = recovery_matrix(cal)
            naive.append(naive_f_ev(s))
            corr.append(f_ev_from_reads(s, R))
        rows[rec_ev] = {
            "f_true": f_true,
            "naive_mean": float(np.nanmean(naive)), "naive_bias": float(np.nanmean(naive) - f_true),
            "corrected_mean": float(np.nanmean(corr)), "corrected_bias": float(np.nanmean(corr) - f_true),
        }
    return rows


# ---- (2) coverage: calibration-aware vs calibration-ignoring --------------------
def _ci_ignoring_calibration(sample, cal, n_boot, seed):
    """Fixed-R bootstrap: resample ONLY the test reads, hold R at its point estimate.
    This is the 'quadrature-style' CI that drops calibration uncertainty."""
    rng = np.random.default_rng(seed)
    R = recovery_matrix(cal)
    if R is None:
        return None
    fh = []
    for _ in range(n_boot):
        s_b = SampleReads(
            base=sample.base[rng.integers(0, len(sample.base), len(sample.base))],
            ev=sample.ev[rng.integers(0, len(sample.ev), len(sample.ev))],
            sup=sample.sup[rng.integers(0, len(sample.sup), len(sample.sup))])
        v = f_ev_from_reads(s_b, R)
        if not np.isnan(v):
            fh.append(v)
    if len(fh) < 50:
        return None
    return float(np.percentile(fh, 2.5)), float(np.percentile(fh, 97.5))


def experiment_coverage(rng):
    f_true, fold, cv, n = 0.25, 30.0, 0.20, 6
    rec_ev, rec_sup, c_se, c_es, spike_fold = 0.5, 0.9, 0.15, 0.10, 20.0
    n_sim, n_boot = 200, 500
    hit_aware = hit_ignore = tot = 0
    for i in range(n_sim):
        s = make_sample(f_true, fold, rec_ev, rec_sup, c_se, c_es, cv, n, rng)
        cal = make_calibration(rec_ev, rec_sup, c_se, c_es, spike_fold, cv, 6, rng)
        aware = bootstrap_ci(s, cal, n_boot=n_boot, seed=1000 + i)
        ignore = _ci_ignoring_calibration(s, cal, n_boot, seed=5000 + i)
        if aware is None or ignore is None:
            continue
        tot += 1
        hit_aware += int(aware["ci_lo"] <= f_true <= aware["ci_hi"])
        hit_ignore += int(ignore[0] <= f_true <= ignore[1])
    return {
        "n_sim_valid": tot, "f_true": f_true,
        "coverage_calibration_aware": hit_aware / tot if tot else None,
        "coverage_ignoring_calibration": hit_ignore / tot if tot else None,
        "target": 0.95,
    }


# ---- (3) abstention: QC gates fire exactly when they should ----------------------
def experiment_abstention(rng):
    fold, cv, n, spike_fold = 30.0, 0.20, 8, 20.0
    # per-scenario true f_EV so we can show DECISIVE calls AND honest abstention
    scenarios = {
        "clean_meaningful":  dict(f=0.50, rec_ev=0.7, rec_sup=0.9, c_se=0.10, c_es=0.08, purity=True),
        "clean_negligible":  dict(f=0.03, rec_ev=0.7, rec_sup=0.9, c_se=0.10, c_es=0.08, purity=True),
        "ambiguous_midband": dict(f=0.25, rec_ev=0.7, rec_sup=0.9, c_se=0.10, c_es=0.08, purity=True),
        "ill_conditioned":   dict(f=0.25, rec_ev=0.5, rec_sup=0.5, c_se=0.45, c_es=0.45, purity=True),
        "recovery_too_low":  dict(f=0.25, rec_ev=0.1, rec_sup=0.9, c_se=0.10, c_es=0.08, purity=True),
        "purity_failed":     dict(f=0.25, rec_ev=0.7, rec_sup=0.9, c_se=0.10, c_es=0.08, purity=False),
    }
    res = {}
    for name, p in scenarios.items():
        s = make_sample(p["f"], fold, p["rec_ev"], p["rec_sup"], p["c_se"], p["c_es"], cv, n, rng)
        cal = make_calibration(p["rec_ev"], p["rec_sup"], p["c_se"], p["c_es"], spike_fold, cv, 8, rng)
        out = estimate_f_ev(s, cal, purity_pass=p["purity"], n_boot=800, seed=777)
        res[name] = {"f_true": p["f"], "decision": out["decision"], "qc_passed": out["qc_passed"],
                     "qc_flags": out["qc_flags"],
                     "f_ev_point": out.get("f_ev_point"), "ci": out.get("ci")}
    return res


def main():
    rng = np.random.default_rng(20261212)
    out = {
        "pipeline_fingerprint": pipeline_fingerprint(),
        "qc_config": QCConfig().__dict__, "decision_config": DecisionConfig().__dict__,
        "bias": experiment_bias(rng),
        "coverage": experiment_coverage(rng),
        "abstention": experiment_abstention(rng),
    }

    # ---- checks that gate "locked" (printed; the test file enforces them) -------
    bias_ok = all(abs(v["corrected_bias"]) < 0.03 and
                  abs(v["corrected_bias"]) < abs(v["naive_bias"]) - 1e-9
                  for k, v in out["bias"].items() if k != 1.0)
    cov = out["coverage"]
    cov_ok = (cov["coverage_calibration_aware"] >= 0.90 and
              cov["coverage_calibration_aware"] > cov["coverage_ignoring_calibration"])
    ab = out["abstention"]
    ab_ok = (ab["clean_meaningful"]["decision"] == "MEANINGFUL_EV_CONTRIBUTION" and
             ab["clean_negligible"]["decision"] == "NEGLIGIBLE_EV_CONTRIBUTION" and
             ab["ambiguous_midband"]["decision"].startswith(("INTERMEDIATE", "INCONCLUSIVE")) and
             ab["ill_conditioned"]["decision"].startswith("ABSTAIN") and
             ab["recovery_too_low"]["decision"].startswith("ABSTAIN") and
             ab["purity_failed"]["decision"].startswith("ABSTAIN"))
    out["locked_checks"] = {"unbiasedness": bias_ok, "coverage": cov_ok, "abstention": ab_ok,
                            "all_pass": bool(bias_ok and cov_ok and ab_ok)}

    os.makedirs(os.path.join(ROOT, "results", "p2_design"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "p2_design", "pipeline_validation.json"), "w") as f:
        json.dump(out, f, indent=2)

    _figure(out)
    _console(out)


def _figure(out):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))

    # panel 1: bias vs recovery
    recs = sorted(out["bias"].keys(), reverse=True)
    naive = [out["bias"][r]["naive_mean"] for r in recs]
    corr = [out["bias"][r]["corrected_mean"] for r in recs]
    x = np.arange(len(recs))
    ax[0].axhline(0.25, ls="--", color="k", lw=1, label="true f$_{EV}$=0.25")
    ax[0].plot(x, naive, marker="o", color="#b5651d", label="naive (uncorrected)")
    ax[0].plot(x, corr, marker="s", color="#2a7f62", label="locked (corrected)")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"rec_ev={r}" for r in recs], fontsize=8)
    ax[0].set_ylabel("mean estimated f$_{EV}$"); ax[0].set_ylim(0, 0.4)
    ax[0].set_title("(1) Unbiasedness: corrected recovers truth")
    ax[0].legend(fontsize=8)

    # panel 2: coverage
    cov = out["coverage"]
    labels = ["calibration-\naware (locked)", "ignores\ncalibration"]
    vals = [cov["coverage_calibration_aware"], cov["coverage_ignoring_calibration"]]
    bars = ax[1].bar(labels, vals, color=["#2a7f62", "#b5651d"])
    ax[1].axhline(0.95, ls="--", color="k", lw=1); ax[1].text(-0.4, 0.96, "95% target", fontsize=8)
    ax[1].set_ylabel("CI coverage of true f$_{EV}$"); ax[1].set_ylim(0, 1.05)
    ax[1].set_title("(2) Calibration-aware CI covers; naive under-covers")
    for b, v in zip(bars, vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)

    # panel 3: abstention outcomes
    ab = out["abstention"]
    names = list(ab.keys())
    y = np.arange(len(names))
    # green = decisive call returned; red = abstained (QC fail or inconclusive)
    decisive = [not ab[n]["decision"].startswith(("ABSTAIN", "INCONCLUSIVE")) for n in names]
    colors = ["#2a7f62" if d else "#c0392b" for d in decisive]
    ax[2].barh(y, [1] * len(names), color=colors)
    for i, n in enumerate(names):
        ax[2].text(0.02, i, f"{n}: {ab[n]['decision']}", va="center", fontsize=7.5, color="white")
    ax[2].set_yticks([]); ax[2].set_xticks([])
    ax[2].set_title("(3) Decisive call (green) vs honest abstain (red)")
    ax[2].invert_yaxis()

    fig.suptitle("P2: locked EV-fraction pipeline -- validation on simulated ground truth",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    figpath = os.path.join(ROOT, "results", "p2_design", "pipeline_validation.png")
    fig.savefig(figpath, dpi=150, bbox_inches="tight")
    print(f"wrote {figpath}")


def _console(out):
    print(f"pipeline fingerprint: {out['pipeline_fingerprint']}")
    print("=== (1) bias (true f_EV=0.25) ===")
    for r, v in sorted(out["bias"].items(), reverse=True):
        print(f"  rec_ev={r}: naive={v['naive_mean']:.3f} (bias {v['naive_bias']:+.3f})  "
              f"corrected={v['corrected_mean']:.3f} (bias {v['corrected_bias']:+.3f})")
    c = out["coverage"]
    print(f"=== (2) coverage (n={c['n_sim_valid']}) ===")
    print(f"  calibration-aware={c['coverage_calibration_aware']:.3f}  "
          f"ignoring-calibration={c['coverage_ignoring_calibration']:.3f}  target=0.95")
    print("=== (3) abstention ===")
    for n, v in out["abstention"].items():
        print(f"  {n}: {v['decision']} (qc_passed={v['qc_passed']})")
    print(f"=== LOCKED CHECKS: {out['locked_checks']} ===")


if __name__ == "__main__":
    main()
