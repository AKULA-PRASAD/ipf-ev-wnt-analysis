"""
LOCKED analysis pipeline for the EV-vs-soluble PERTURBATION arm (P2-WP1/WP2).

Causal counterpart to the fractionation estimator (ev_fraction_pipeline.py). That one
physically separates conditioned medium and asks "how much activity is in the EV
fraction"; this one leaves the medium intact, perturbs the EV channel, and asks "how
much of the activity is causally EV-dependent." Agreement between the two is the strong
evidence; disagreement flags an artifact. Pre-registered and frozen so there is zero
analytic flexibility once data exist (leakage control; pre-registered gates).

-------------------------------------------------------------------------------
WHY A SEPARATE MODEL FROM experiment_design.ARMS
-------------------------------------------------------------------------------
experiment_design.py's world-C arms encode the eta-track question (cytosolic DELIVERY
vs SURFACE), where EV depletion scales both routes. WNT3A is different (WP2): the
EV-borne and soluble forms BOTH signal through the SAME FZD/LRP surface receptor, so
the discriminator is whether removing EVs removes the activity. This module encodes
that EV-vs-soluble model; the eta-track arms remain the separate EV-miRNA cargo track.

-------------------------------------------------------------------------------
MODEL
-------------------------------------------------------------------------------
Baseline activity A = E + U  (E = EV-borne, U = soluble/unbound), both via FZD/LRP.
Estimand f_EV = E / (E + U)  -- the SAME estimand as the fractionation pipeline.
Arms (response relative to baseline = 1), with PARTIAL, MEASURED efficiencies:
  * ev_depletion  (eff d): removes fraction d of EV-borne ligand
        r_d = R_evdep/R_base = 1 - d * f_EV
  * ligand_neutral(eff a): removes all ligand (anti-WNT / porcupine Wnt-C59)
        r_a = 1 - a                      -> positive control: signal is WNT-dependent
  * receptor_block(eff b): blocks FZD/LRP signalling
        r_b = 1 - b                      -> positive control: signal is receptor-mediated

ESTIMATOR (recovery-style correction, grounded):
    f_EV_causal = (1 - r_d) / d_hat      (clamped to [0,1])
where d_hat is the EV-depletion efficiency MEASURED by an orthogonal EV assay (particle
count / EV marker in depleted vs baseline medium), NOT assumed -- partial knockdown
(GW4869 ~35-50%, Rab27a ~50%; research C) biases the naive drop (1 - r_d) low by exactly
d, so dividing by the measured d is the correction. This mirrors recovery=recovered/input
in the fractionation pipeline.

UNCERTAINTY: calibration-aware bootstrap over arm reads AND the d-calibration reads.
QC: ligand- and receptor-dependence must be demonstrated (else the reporter response is
not the thing we think) and d_hat must clear a floor. DECISION: band test with calibrated
abstention; optional concordance check against the fractionation f_EV.
"""
from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass

import numpy as np

PIPELINE_NAME = "ev_vs_soluble_perturbation"
PIPELINE_VERSION = "1.0.0"
ARMS = ["baseline", "ev_depletion", "ligand_neutral", "receptor_block"]


@dataclass(frozen=True)
class QCConfig:
    min_ligand_neutral_drop: float = 0.50   # neutralization must remove >=50% -> WNT-dependent
    min_receptor_block_drop: float = 0.50   # receptor block must remove >=50% -> FZD/LRP-mediated
    depletion_eff_floor: float = 0.30       # measured d below this -> correction unstable
    min_baseline_snr: float = 3.0


@dataclass(frozen=True)
class DecisionConfig:
    negligible_at_or_below: float = 0.10
    meaningful_at_or_above: float = 0.30


@dataclass(frozen=True)
class ArmReads:
    """Replicate reporter reads for each perturbation arm (same reporter/units).

    `floor` is the assay's no-WNT zero (reporter with no ligand signal, e.g. no
    conditioned medium / saturating inhibitor). It is subtracted from every arm so
    the ratios are taken on activity ABOVE the vehicle floor, not raw reporter level;
    without it the estimate is diluted by baseline/(baseline+activity).
    """
    baseline: np.ndarray
    ev_depletion: np.ndarray
    ligand_neutral: np.ndarray
    receptor_block: np.ndarray
    floor: np.ndarray


@dataclass(frozen=True)
class DepletionCalibration:
    """Orthogonal EV-quantification reads (e.g. particle count / CD63) that measure how
    much the EV-depletion treatment actually removed: d = 1 - depleted/baseline."""
    ev_quant_baseline: np.ndarray
    ev_quant_depleted: np.ndarray


def _mean(a: np.ndarray) -> float:
    return float(np.mean(a))


def depletion_efficiency(cal: DepletionCalibration):
    base = _mean(cal.ev_quant_baseline)
    dep = _mean(cal.ev_quant_depleted)
    if base <= 0:
        return None
    return max(0.0, min(1.0, 1.0 - dep / base))


def arm_ratio(arm_reads: np.ndarray, baseline: np.ndarray, floor: np.ndarray) -> float:
    """Activity(arm) / Activity(baseline), activity measured above the no-WNT floor."""
    f0 = _mean(floor)
    denom = _mean(baseline) - f0
    return (_mean(arm_reads) - f0) / denom if denom > 0 else np.nan


def f_ev_causal(reads: ArmReads, d_hat: float) -> float:
    """Corrected causal EV-borne fraction = (1 - r_d) / d_hat, clamped to [0,1]."""
    r_d = arm_ratio(reads.ev_depletion, reads.baseline, reads.floor)
    if d_hat is None or d_hat <= 0 or np.isnan(r_d):
        return np.nan
    f = (1.0 - r_d) / d_hat
    return float(min(max(f, 0.0), 1.0))


def naive_f_ev_causal(reads: ArmReads) -> float:
    """Uncorrected drop = 1 - r_d (biased low by the depletion efficiency)."""
    r_d = arm_ratio(reads.ev_depletion, reads.baseline, reads.floor)
    return float(min(max(1.0 - r_d, 0.0), 1.0)) if not np.isnan(r_d) else np.nan


def run_qc(reads: ArmReads, cal: DepletionCalibration, d_hat, qc: QCConfig):
    flags = []
    if d_hat is None:
        return False, ["depletion_calibration_failed: no measurable baseline EV signal"]
    neutral_drop = 1.0 - arm_ratio(reads.ligand_neutral, reads.baseline, reads.floor)
    block_drop = 1.0 - arm_ratio(reads.receptor_block, reads.baseline, reads.floor)
    if neutral_drop < qc.min_ligand_neutral_drop:
        flags.append(f"not_ligand_dependent: neutralization drop {neutral_drop:.2f} "
                     f"< {qc.min_ligand_neutral_drop} (reporter response is not WNT-driven)")
    if block_drop < qc.min_receptor_block_drop:
        flags.append(f"not_receptor_dependent: receptor-block drop {block_drop:.2f} "
                     f"< {qc.min_receptor_block_drop} (not FZD/LRP-mediated)")
    if d_hat < qc.depletion_eff_floor:
        flags.append(f"depletion_too_weak: measured d {d_hat:.2f} < {qc.depletion_eff_floor} "
                     f"(correction by 1/d is unstable)")
    base_sd = float(np.std(reads.baseline, ddof=1)) if len(reads.baseline) > 1 else np.inf
    snr = (_mean(reads.baseline) - _mean(reads.floor)) / (base_sd + 1e-12)
    if snr < qc.min_baseline_snr:
        flags.append(f"baseline_below_snr: snr {snr:.2f} < {qc.min_baseline_snr}")
    return (len(flags) == 0), flags


def _resample(a, rng):
    return a[rng.integers(0, len(a), size=len(a))]


def bootstrap_ci(reads: ArmReads, cal: DepletionCalibration, n_boot=2000, ci=95.0,
                 seed=20261212):
    rng = np.random.default_rng(seed)
    fh = []
    for _ in range(n_boot):
        rb = ArmReads(
            baseline=_resample(reads.baseline, rng),
            ev_depletion=_resample(reads.ev_depletion, rng),
            ligand_neutral=_resample(reads.ligand_neutral, rng),
            receptor_block=_resample(reads.receptor_block, rng),
            floor=_resample(reads.floor, rng))
        cb = DepletionCalibration(
            ev_quant_baseline=_resample(cal.ev_quant_baseline, rng),
            ev_quant_depleted=_resample(cal.ev_quant_depleted, rng))
        d_b = depletion_efficiency(cb)
        if d_b is None or d_b <= 0:
            continue
        v = f_ev_causal(rb, d_b)
        if not np.isnan(v):
            fh.append(v)
    fh = np.array(fh)
    if len(fh) < max(50, 0.5 * n_boot):
        return None
    lo = float(np.percentile(fh, (100 - ci) / 2))
    hi = float(np.percentile(fh, 100 - (100 - ci) / 2))
    return {"ci_lo": lo, "ci_hi": hi, "ci_width": hi - lo, "n_valid_boot": len(fh)}


def decide(ci_lo, ci_hi, dc: DecisionConfig):
    neg, mean = dc.negligible_at_or_below, dc.meaningful_at_or_above
    if ci_hi <= neg:
        return "NEGLIGIBLE_EV_DEPENDENCE", f"CI [{ci_lo:.2f},{ci_hi:.2f}] <= {neg}"
    if ci_lo >= mean:
        return "MEANINGFUL_EV_DEPENDENCE", f"CI [{ci_lo:.2f},{ci_hi:.2f}] >= {mean}"
    if ci_lo > neg and ci_hi < mean:
        return "INTERMEDIATE_EV_DEPENDENCE", f"CI [{ci_lo:.2f},{ci_hi:.2f}] within ({neg},{mean})"
    return "INCONCLUSIVE_ABSTAIN", f"CI [{ci_lo:.2f},{ci_hi:.2f}] straddles a boundary"


def concordance(f_perturb_ci, f_fraction_ci):
    """Optional cross-check vs the fractionation pipeline: do the two 95% CIs overlap?"""
    if f_perturb_ci is None or f_fraction_ci is None:
        return None
    lo = max(f_perturb_ci["ci_lo"], f_fraction_ci["ci_lo"])
    hi = min(f_perturb_ci["ci_hi"], f_fraction_ci["ci_hi"])
    return {"overlap": bool(lo <= hi),
            "note": ("agreement between causal and physical estimates" if lo <= hi
                     else "DISAGREEMENT: one method is biased -> investigate before trusting")}


def estimate(reads: ArmReads, cal: DepletionCalibration, *, qc: QCConfig = QCConfig(),
             dc: DecisionConfig = DecisionConfig(), fraction_ci: dict = None,
             n_boot: int = 2000, seed: int = 20261212) -> dict:
    """Run the full locked perturbation pipeline on one experiment."""
    d_hat = depletion_efficiency(cal)
    passed, flags = run_qc(reads, cal, d_hat, qc)
    out = {"pipeline": f"{PIPELINE_NAME} v{PIPELINE_VERSION}",
           "fingerprint": pipeline_fingerprint(),
           "measured_depletion_efficiency": d_hat,
           "qc_passed": passed, "qc_flags": flags}
    if not passed:
        out.update({"decision": "ABSTAIN_QC_FAIL", "f_ev_causal": None, "ci": None})
        return out
    f_point = f_ev_causal(reads, d_hat)
    boot = bootstrap_ci(reads, cal, n_boot=n_boot, seed=seed)
    if boot is None or np.isnan(f_point):
        out.update({"decision": "ABSTAIN_UNSTABLE", "f_ev_causal": None, "ci": None})
        return out
    decision, reason = decide(boot["ci_lo"], boot["ci_hi"], dc)
    out.update({"f_ev_causal": float(f_point), "naive_f_ev_causal": naive_f_ev_causal(reads),
                "ci": boot, "decision": decision, "decision_reason": reason,
                "concordance_with_fractionation": concordance(boot, fraction_ci)})
    return out


def pipeline_fingerprint() -> str:
    objs = [QCConfig, DecisionConfig, depletion_efficiency, arm_ratio, f_ev_causal,
            naive_f_ev_causal, run_qc, bootstrap_ci, decide, concordance, estimate]
    src = "".join(inspect.getsource(o) for o in objs) + PIPELINE_VERSION
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
