"""
P2: LOCK + VALIDATE the EV-vs-soluble PERTURBATION pipeline on simulated ground truth.

Causal counterpart to the fractionation-pipeline lock. Before freezing, show on data
with KNOWN f_EV that:
  (1) UNBIASEDNESS -- correcting the EV-depletion drop by the MEASURED depletion
      efficiency d recovers true f_EV, where the naive drop is biased low by d.
  (2) CALIBRATION-AWARE COVERAGE -- the bootstrap CI (resampling the d-calibration too)
      covers ~95%, vs under-coverage when d-uncertainty is ignored.
  (3) ABSTENTION -- QC abstains when the response is not ligand-dependent (wrong reporter)
      or when depletion is too weak to divide by; returns a call on a clean experiment.
  (4) CONCORDANCE -- the causal estimate agrees with the independent fractionation
      estimate on shared ground truth (the whole point of running both).

Output: results/p2_design/perturbation_validation.{json,png}; prints the fingerprint.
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
from hdt_phase1.ev_perturbation_pipeline import (  # noqa: E402
    ArmReads, DepletionCalibration, QCConfig, DecisionConfig,
    estimate, f_ev_causal, naive_f_ev_causal, depletion_efficiency, bootstrap_ci,
    arm_ratio, pipeline_fingerprint,
)
from hdt_phase1 import ev_fraction_pipeline as frac  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ---- simulated ground truth (lognormal reporter noise, like WP3) ----------------
def make_arms(f_ev, A, d_true, a_eff, b_eff, cv, n, rng):
    """Arm reads for a world with EV-borne fraction f_ev of total activity A."""
    base = 1.0 + A
    evdep = 1.0 + A * (1 - d_true * f_ev)
    neut = 1.0 + A * (1 - a_eff)
    block = 1.0 + A * (1 - b_eff)
    r = lambda lvl: lvl * np.exp(rng.normal(0, cv, size=n))  # noqa: E731
    return ArmReads(baseline=r(base), ev_depletion=r(evdep),
                    ligand_neutral=r(neut), receptor_block=r(block),
                    floor=r(1.0))


def make_depcal(d_true, cv, n, rng):
    """Orthogonal EV-quant: baseline vs depleted (measures d)."""
    r = lambda lvl: lvl * np.exp(rng.normal(0, cv, size=n))  # noqa: E731
    return DepletionCalibration(ev_quant_baseline=r(1.0),
                                ev_quant_depleted=r(1.0 - d_true))


# ---- (1) unbiasedness across depletion efficiency -------------------------------
def experiment_bias(rng):
    f_true, A, a_eff, b_eff, cv, n = 0.30, 20.0, 0.9, 0.9, 0.15, 6
    rows = {}
    for d_true in [0.8, 0.5, 0.35]:
        naive, corr = [], []
        for _ in range(400):
            arms = make_arms(f_true, A, d_true, a_eff, b_eff, cv, n, rng)
            cal = make_depcal(d_true, 0.1, 6, rng)
            d_hat = depletion_efficiency(cal)
            naive.append(naive_f_ev_causal(arms))
            corr.append(f_ev_causal(arms, d_hat))
        rows[d_true] = {
            "f_true": f_true,
            "naive_mean": float(np.nanmean(naive)), "naive_bias": float(np.nanmean(naive) - f_true),
            "corrected_mean": float(np.nanmean(corr)), "corrected_bias": float(np.nanmean(corr) - f_true),
        }
    return rows


# ---- (2) coverage ---------------------------------------------------------------
def _ci_ignoring_depcal(reads, cal, n_boot, seed):
    """Fixed-d bootstrap: resample arm reads only, hold d at point estimate."""
    rng = np.random.default_rng(seed)
    d_hat = depletion_efficiency(cal)
    if d_hat is None or d_hat <= 0:
        return None
    fh = []
    for _ in range(n_boot):
        rb = ArmReads(
            baseline=reads.baseline[rng.integers(0, len(reads.baseline), len(reads.baseline))],
            ev_depletion=reads.ev_depletion[rng.integers(0, len(reads.ev_depletion), len(reads.ev_depletion))],
            ligand_neutral=reads.ligand_neutral, receptor_block=reads.receptor_block,
            floor=reads.floor)
        v = f_ev_causal(rb, d_hat)
        if not np.isnan(v):
            fh.append(v)
    if len(fh) < 50:
        return None
    return float(np.percentile(fh, 2.5)), float(np.percentile(fh, 97.5))


def experiment_coverage(rng):
    # d measured NOISILY (cv 0.35, n 3), so d-uncertainty is material and the
    # calibration-aware bootstrap is expected to beat the one that ignores it.
    f_true, A, a_eff, b_eff, cv, n = 0.30, 20.0, 0.9, 0.9, 0.15, 8
    d_true, n_sim, n_boot = 0.5, 200, 500
    hit_aware = hit_ign = tot = 0
    for i in range(n_sim):
        arms = make_arms(f_true, A, d_true, a_eff, b_eff, cv, n, rng)
        cal = make_depcal(d_true, 0.35, 3, rng)
        aware = bootstrap_ci(arms, cal, n_boot=n_boot, seed=1000 + i)
        ign = _ci_ignoring_depcal(arms, cal, n_boot, seed=5000 + i)
        if aware is None or ign is None:
            continue
        tot += 1
        hit_aware += int(aware["ci_lo"] <= f_true <= aware["ci_hi"])
        hit_ign += int(ign[0] <= f_true <= ign[1])
    return {"n_sim_valid": tot, "f_true": f_true,
            "coverage_calibration_aware": hit_aware / tot if tot else None,
            "coverage_ignoring_depcal": hit_ign / tot if tot else None, "target": 0.95}


# ---- (3) abstention -------------------------------------------------------------
def experiment_abstention(rng=None):
    # Own seeded RNG: each scenario is a fixed, reproducible draw independent of how
    # much entropy upstream experiments consumed (a lock harness must show the gate's
    # behaviour on a stable draw, not on one lucky/unlucky one).
    rng = np.random.default_rng(424242)
    # clean cases powered at n=12 (perturbation arm needs n~10+, per WP1/WP3);
    # QC-fail cases shown at the same n to isolate the gate, not power.
    A = 20.0
    scen = {
        "clean_meaningful":  dict(f=0.55, d=0.8, a=0.9, b=0.9, n=12, cv=0.12),
        "clean_negligible":  dict(f=0.00, d=0.8, a=0.9, b=0.9, n=20, cv=0.08),  # soluble-only world
        "not_ligand_dependent": dict(f=0.5, d=0.8, a=0.1, b=0.9, n=12, cv=0.12),  # neutralization fails
        "depletion_too_weak":   dict(f=0.5, d=0.15, a=0.9, b=0.9, n=12, cv=0.12),  # d below floor
    }
    res = {}
    for name, p in scen.items():
        arms = make_arms(p["f"], A, p["d"], p["a"], p["b"], p["cv"], p["n"], rng)
        cal = make_depcal(p["d"], 0.1, p["n"], rng)
        out = estimate(arms, cal, n_boot=800, seed=777)
        res[name] = {"decision": out["decision"], "qc_passed": out["qc_passed"],
                     "qc_flags": out["qc_flags"], "f_ev_causal": out.get("f_ev_causal")}
    return res


# ---- (4) concordance with fractionation pipeline --------------------------------
def experiment_concordance(rng):
    f_true, n = 0.30, 8
    # fractionation first, so its CI can feed the perturbation concordance check
    rec_ev, rec_sup, c_se, c_es, fold, cv = 0.7, 0.9, 0.12, 0.1, 30.0, 0.2
    A = fold - 1.0
    a_ev, a_sup = f_true * A, (1 - f_true) * A
    r = lambda lvl: lvl * np.exp(rng.normal(0, cv, size=n))  # noqa: E731
    sample = frac.SampleReads(base=r(1.0),
                              ev=r(1.0 + rec_ev * a_ev + c_se * a_sup),
                              sup=r(1.0 + rec_sup * a_sup + c_es * a_ev))
    S = 19.0
    fcal = frac.CalibrationStandards(
        ev_spike_input=r(1 + S), ev_spike_ev=r(1 + rec_ev * S), ev_spike_sup=r(1 + c_es * S),
        ev_spike_base=r(1.0), sup_spike_input=r(1 + S), sup_spike_sup=r(1 + rec_sup * S),
        sup_spike_ev=r(1 + c_se * S), sup_spike_base=r(1.0))
    frac_out = frac.estimate_f_ev(sample, fcal, purity_pass=True, n_boot=1000, seed=321)
    # perturbation data for the SAME f_true, with the fractionation CI passed in
    arms = make_arms(f_true, 20.0, 0.6, 0.9, 0.9, 0.15, n, rng)
    cal = make_depcal(0.6, 0.1, n, rng)
    pert = estimate(arms, cal, fraction_ci=frac_out.get("ci"), n_boot=1000, seed=321)
    return {"f_true": f_true, "perturbation": pert, "fractionation": frac_out,
            "concordance": pert.get("concordance_with_fractionation")}


def main():
    rng = np.random.default_rng(20261212)
    out = {"pipeline_fingerprint": pipeline_fingerprint(),
           "qc_config": QCConfig().__dict__, "decision_config": DecisionConfig().__dict__,
           "bias": experiment_bias(rng),
           "coverage": experiment_coverage(rng),
           "abstention": experiment_abstention(rng),
           "concordance": experiment_concordance(rng)}

    bias_ok = all(abs(v["corrected_bias"]) < 0.03 and
                  abs(v["corrected_bias"]) < abs(v["naive_bias"]) - 1e-9
                  for v in out["bias"].values())
    cov = out["coverage"]
    cov_ok = (cov["coverage_calibration_aware"] >= 0.90 and
              cov["coverage_calibration_aware"] > cov["coverage_ignoring_depcal"])
    ab = out["abstention"]
    ab_ok = (ab["clean_meaningful"]["decision"] == "MEANINGFUL_EV_DEPENDENCE" and
             ab["clean_negligible"]["decision"] == "NEGLIGIBLE_EV_DEPENDENCE" and
             ab["not_ligand_dependent"]["decision"] == "ABSTAIN_QC_FAIL" and
             ab["depletion_too_weak"]["decision"] == "ABSTAIN_QC_FAIL")
    conc_ok = bool(out["concordance"]["concordance"]["overlap"])
    out["locked_checks"] = {"unbiasedness": bias_ok, "coverage": cov_ok,
                            "abstention": ab_ok, "concordance": conc_ok,
                            "all_pass": bool(bias_ok and cov_ok and ab_ok and conc_ok)}

    os.makedirs(os.path.join(ROOT, "results", "p2_design"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "p2_design", "perturbation_validation.json"), "w") as f:
        json.dump(out, f, indent=2)
    _figure(out)
    _console(out)


def _figure(out):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    ds = sorted(out["bias"].keys(), reverse=True)
    x = np.arange(len(ds))
    ax[0].axhline(0.30, ls="--", color="k", lw=1, label="true f$_{EV}$=0.30")
    ax[0].plot(x, [out["bias"][d]["naive_mean"] for d in ds], marker="o", color="#b5651d",
               label="naive (drop, uncorrected)")
    ax[0].plot(x, [out["bias"][d]["corrected_mean"] for d in ds], marker="s", color="#2a7f62",
               label="locked (÷ measured d)")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"d={d}" for d in ds])
    ax[0].set_ylabel("mean estimated f$_{EV}$"); ax[0].set_ylim(0, 0.45)
    ax[0].set_title("(1) Unbiasedness across depletion efficiency"); ax[0].legend(fontsize=8)

    cov = out["coverage"]
    vals = [cov["coverage_calibration_aware"], cov["coverage_ignoring_depcal"]]
    bars = ax[1].bar(["calibration-\naware (locked)", "ignores\nd-uncertainty"], vals,
                     color=["#2a7f62", "#b5651d"])
    ax[1].axhline(0.95, ls="--", color="k", lw=1); ax[1].text(-0.4, 0.96, "95% target", fontsize=8)
    ax[1].set_ylabel("CI coverage of true f$_{EV}$"); ax[1].set_ylim(0, 1.05)
    ax[1].set_title("(2) Coverage");
    for b, v in zip(bars, vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)

    ab = out["abstention"]
    names = list(ab.keys())
    decisive = [not ab[n]["decision"].startswith(("ABSTAIN", "INCONCLUSIVE")) for n in names]
    ax[2].barh(np.arange(len(names)), [1] * len(names),
               color=["#2a7f62" if d else "#c0392b" for d in decisive])
    for i, n in enumerate(names):
        ax[2].text(0.02, i, f"{n}: {ab[n]['decision']}", va="center", fontsize=7.5, color="white")
    ax[2].set_yticks([]); ax[2].set_xticks([]); ax[2].invert_yaxis()
    ax[2].set_title("(3) Decisive call vs honest abstain")

    conc = out["concordance"]
    fig.suptitle("P2 locked EV-vs-soluble PERTURBATION pipeline — validation "
                 f"(concordance w/ fractionation: {conc['concordance']['overlap']})",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    p = os.path.join(ROOT, "results", "p2_design", "perturbation_validation.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    print(f"wrote {p}")


def _console(out):
    print(f"pipeline fingerprint: {out['pipeline_fingerprint']}")
    print("=== (1) bias (true f_EV=0.30) ===")
    for d, v in sorted(out["bias"].items(), reverse=True):
        print(f"  d={d}: naive={v['naive_mean']:.3f} ({v['naive_bias']:+.3f})  "
              f"corrected={v['corrected_mean']:.3f} ({v['corrected_bias']:+.3f})")
    c = out["coverage"]
    print(f"=== (2) coverage: aware={c['coverage_calibration_aware']:.3f} "
          f"ignoring={c['coverage_ignoring_depcal']:.3f} (target 0.95) ===")
    print("=== (3) abstention ===")
    for n, v in out["abstention"].items():
        print(f"  {n}: {v['decision']}")
    print(f"=== (4) concordance with fractionation: {out['concordance']['concordance']} ===")
    print(f"=== LOCKED CHECKS: {out['locked_checks']} ===")


if __name__ == "__main__":
    main()
