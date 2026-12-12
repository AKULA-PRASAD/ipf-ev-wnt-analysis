"""
LOCKED analysis pipeline for the EV-borne fraction of Wnt activity (P2-WP3 / WP3b).

This module is the PRE-REGISTERED estimator that will be applied to the Phase-2
conditioned-medium (CM) fractionation data when it exists. It is frozen on purpose:
the estimand, the recovery/purity correction, the uncertainty model, the QC gates
and the decision rule are all fixed here in code, so that when real data arrive
there is ZERO analytic flexibility (leakage control, falsify-first testing,
and calibrated abstention are built in). Any change is a NEW pipeline version, not
a re-tune of this one. `pipeline_fingerprint()` hashes the load-bearing source so a
drift is detectable.

-------------------------------------------------------------------------------
ESTIMAND (unchanged from WP3/WP3b)
-------------------------------------------------------------------------------
    f_EV = EV-borne activity / (EV-borne + soluble activity)
where "activity" is reporter signal above baseline (WNT3A: beta-catenin/TCF;
WNT5A: ATF2-luc or proliferation -- the pipeline is readout-agnostic, it takes
replicate reads).

-------------------------------------------------------------------------------
MEASUREMENT / MIXING MODEL  (grounded, not ad hoc)
-------------------------------------------------------------------------------
Fractionation is imperfect: the EV pellet recovers only part of the true EV
activity (recovery rec_ev < 1) and is contaminated by soluble activity (c_se),
and vice versa for the supernatant. The measured activities-above-baseline are a
linear mix of the true ones:

    [ m_ev  ]   [ rec_ev   c_se   ] [ a_ev  ]
    [       ] = [                  ] [       ]              m = R a
    [ m_sup ]   [ c_es     rec_sup ] [ a_sup ]

R is measured by CALIBRATION (not fit to the test data), as recovered/INPUT so the
entries are absolute transfer coefficients (recovery = recovered activity / spiked
input activity; the input is an unfractionated aliquot of the spike):
  * a pure-EV spike-in standard (recombinant EVs carrying a heterologous reporter,
    Geeurickx et al. 2019 Nat Commun) with a_sup=0 gives column 1 -> rec_ev, c_es;
  * a pure-soluble spike-in standard with a_ev=0 gives column 2 -> c_se, rec_sup.
Normalising each column to its own recovered total instead would discard the
relative EV-vs-soluble recovery scale and re-bias f_EV -- so the INPUT anchor is
load-bearing, not optional.
The corrected estimate is the UNMIXING  a = R^{-1} m,  f_EV = a_ev/(a_ev+a_sup).
Naive (uncorrected) f_EV = m_ev/(m_ev+m_sup) is biased whenever R != identity
(WP3 showed recovery biases down ~0.15, purity up ~0.11, and they can cancel).

-------------------------------------------------------------------------------
UNCERTAINTY  (calibration-aware; quadrature is NOT enough)
-------------------------------------------------------------------------------
The CI on f_EV is obtained by a nonparametric bootstrap over BOTH the test-sample
replicate reads AND the calibration replicate reads jointly, so the reported CI
includes calibration uncertainty (adding terms in quadrature would ignore the
shared calibration effect; the deconvolution literature warns on exactly this).

-------------------------------------------------------------------------------
QC GATES (pre-registered) and DECISION RULE (pre-registered; calibrated abstention)
-------------------------------------------------------------------------------
See QCConfig / DecisionConfig defaults below. If any QC gate fails, the pipeline
ABSTAINS with a reason rather than returning a number. Otherwise the f_EV CI is
compared to a negligible/meaningful band; a CI that straddles a boundary returns
INCONCLUSIVE (abstain), never a point call.
"""
from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass, field

import numpy as np

PIPELINE_NAME = "ev_fraction_fractionation"
PIPELINE_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# configuration (all thresholds pre-registered here; changing them = new version)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QCConfig:
    recovery_floor: float = 0.20        # min diagonal recovery; below -> abstain
    max_condition_number: float = 10.0  # R ill-conditioned above -> f_EV unidentifiable
    min_total_activity_snr: float = 3.0 # total (EV+sup) activity must clear baseline SNR
    require_purity_pass: bool = True    # external MISEV purity flag must be True


@dataclass(frozen=True)
class DecisionConfig:
    negligible_at_or_below: float = 0.10
    meaningful_at_or_above: float = 0.30


@dataclass(frozen=True)
class CalibrationStandards:
    """Replicate reporter reads from the two spike-in calibration runs.

    Each array is replicate reads (same units/readout as the test sample).
    *_base are the matched no-spike baselines for each run.
    ev_spike_*  : pure-EV recombinant spike (a_sup=0). ev_spike_input is the
                  unfractionated aliquot (anchors the dose), ev_spike_ev is the
                  EV-pellet read, ev_spike_sup is the supernatant read (EV->sup leak).
    sup_spike_* : pure-soluble spike (a_ev=0). sup_spike_input is the unfractionated
                  aliquot, sup_spike_sup is the supernatant read, sup_spike_ev is the
                  EV-pellet read (sup->EV contamination).
    """
    ev_spike_input: np.ndarray
    ev_spike_ev: np.ndarray
    ev_spike_sup: np.ndarray
    ev_spike_base: np.ndarray
    sup_spike_input: np.ndarray
    sup_spike_sup: np.ndarray
    sup_spike_ev: np.ndarray
    sup_spike_base: np.ndarray


@dataclass(frozen=True)
class SampleReads:
    """Replicate reporter reads for one biological sample's fractions."""
    base: np.ndarray   # baseline (medium only)
    ev: np.ndarray     # EV-pellet fraction
    sup: np.ndarray    # EV-depleted supernatant fraction


# ---------------------------------------------------------------------------
# core estimator pieces
# ---------------------------------------------------------------------------
def _activity_above_baseline(reads: np.ndarray, base: np.ndarray) -> float:
    """Mean activity above baseline (arithmetic; clamped at 0 is NOT done here --
    negative values are allowed through so the unmixing/QC can see them)."""
    return float(np.mean(reads) - np.mean(base))


def recovery_matrix(cal: CalibrationStandards):
    """Estimate R = [[rec_ev, c_se],[c_es, rec_sup]] from the two spike standards.

    Entries are ABSOLUTE transfer coefficients = recovered activity / spiked input
    activity (the input is the unfractionated aliquot of each spike), so the relative
    EV-vs-soluble recovery scale is preserved and the unmixing is unbiased:
        col 1 (EV spike,  dose = ev_input):  rec_ev = ev_in_ev/ev_input, c_es = ev_in_sup/ev_input
        col 2 (sup spike, dose = sup_input): rec_sup = sup_in_sup/sup_input, c_se = sup_in_ev/sup_input
    """
    ev_input = _activity_above_baseline(cal.ev_spike_input, cal.ev_spike_base)
    sup_input = _activity_above_baseline(cal.sup_spike_input, cal.sup_spike_base)
    if ev_input <= 0 or sup_input <= 0:
        return None  # calibration failed (no measurable spike dose); caller abstains
    ev_in_ev = max(_activity_above_baseline(cal.ev_spike_ev, cal.ev_spike_base), 0.0)
    ev_in_sup = max(_activity_above_baseline(cal.ev_spike_sup, cal.ev_spike_base), 0.0)
    sup_in_sup = max(_activity_above_baseline(cal.sup_spike_sup, cal.sup_spike_base), 0.0)
    sup_in_ev = max(_activity_above_baseline(cal.sup_spike_ev, cal.sup_spike_base), 0.0)
    rec_ev = ev_in_ev / ev_input
    c_es = ev_in_sup / ev_input
    rec_sup = sup_in_sup / sup_input
    c_se = sup_in_ev / sup_input
    return np.array([[rec_ev, c_se], [c_es, rec_sup]])


def unmix(m_ev: float, m_sup: float, R: np.ndarray):
    """Solve R a = m for true activities a = [a_ev, a_sup]."""
    a = np.linalg.solve(R, np.array([m_ev, m_sup]))
    return float(a[0]), float(a[1])


def f_ev_from_reads(sample: SampleReads, R: np.ndarray):
    """Corrected f_EV point estimate from one sample's reads and a fixed R."""
    m_ev = _activity_above_baseline(sample.ev, sample.base)
    m_sup = _activity_above_baseline(sample.sup, sample.base)
    a_ev, a_sup = unmix(m_ev, m_sup, R)
    a_ev = max(a_ev, 0.0)
    a_sup = max(a_sup, 0.0)
    denom = a_ev + a_sup
    if denom <= 0:
        return np.nan
    return a_ev / denom


def naive_f_ev(sample: SampleReads) -> float:
    """Uncorrected estimator, for comparison only (expected to be biased)."""
    m_ev = max(_activity_above_baseline(sample.ev, sample.base), 0.0)
    m_sup = max(_activity_above_baseline(sample.sup, sample.base), 0.0)
    denom = m_ev + m_sup
    return m_ev / denom if denom > 0 else np.nan


# ---------------------------------------------------------------------------
# QC gates
# ---------------------------------------------------------------------------
def run_qc(sample: SampleReads, cal: CalibrationStandards, R, qc: QCConfig,
           purity_pass: bool):
    """Return (passed, flags) where flags lists every failed gate with a reason."""
    flags = []
    if R is None:
        return False, ["calibration_failed: a spike standard had no recovered activity"]
    rec_ev, rec_sup = R[0, 0], R[1, 1]
    if rec_ev < qc.recovery_floor or rec_sup < qc.recovery_floor:
        flags.append(f"recovery_below_floor: rec_ev={rec_ev:.2f} rec_sup={rec_sup:.2f} "
                     f"(floor {qc.recovery_floor})")
    cond = float(np.linalg.cond(R))
    if cond > qc.max_condition_number:
        flags.append(f"ill_conditioned_calibration: cond(R)={cond:.1f} "
                     f"(max {qc.max_condition_number}) -> f_EV not identifiable")
    # total activity SNR: (EV+sup) above baseline vs baseline noise
    m_ev = _activity_above_baseline(sample.ev, sample.base)
    m_sup = _activity_above_baseline(sample.sup, sample.base)
    base_sd = float(np.std(sample.base, ddof=1)) if len(sample.base) > 1 else np.inf
    snr = (m_ev + m_sup) / (base_sd + 1e-12)
    if snr < qc.min_total_activity_snr:
        flags.append(f"total_activity_below_snr: snr={snr:.2f} (min {qc.min_total_activity_snr})")
    if qc.require_purity_pass and not purity_pass:
        flags.append("purity_gate_failed: external MISEV purity/particle:protein check not passed")
    return (len(flags) == 0), flags


# ---------------------------------------------------------------------------
# calibration-aware bootstrap
# ---------------------------------------------------------------------------
def _resample(a: np.ndarray, rng) -> np.ndarray:
    return a[rng.integers(0, len(a), size=len(a))]


def bootstrap_ci(sample: SampleReads, cal: CalibrationStandards, n_boot: int = 2000,
                 ci: float = 95.0, seed: int = 20261212):
    """Percentile CI for f_EV, resampling test AND calibration reads jointly."""
    rng = np.random.default_rng(seed)
    fhats = []
    for _ in range(n_boot):
        cal_b = CalibrationStandards(
            ev_spike_input=_resample(cal.ev_spike_input, rng),
            ev_spike_ev=_resample(cal.ev_spike_ev, rng),
            ev_spike_sup=_resample(cal.ev_spike_sup, rng),
            ev_spike_base=_resample(cal.ev_spike_base, rng),
            sup_spike_input=_resample(cal.sup_spike_input, rng),
            sup_spike_sup=_resample(cal.sup_spike_sup, rng),
            sup_spike_ev=_resample(cal.sup_spike_ev, rng),
            sup_spike_base=_resample(cal.sup_spike_base, rng),
        )
        R_b = recovery_matrix(cal_b)
        if R_b is None or np.linalg.cond(R_b) > 1e6:
            continue
        s_b = SampleReads(base=_resample(sample.base, rng),
                          ev=_resample(sample.ev, rng),
                          sup=_resample(sample.sup, rng))
        fh = f_ev_from_reads(s_b, R_b)
        if not np.isnan(fh):
            fhats.append(fh)
    fhats = np.array(fhats)
    if len(fhats) < max(50, 0.5 * n_boot):
        return None  # too many degenerate resamples -> unstable, caller abstains
    lo = float(np.percentile(fhats, (100 - ci) / 2))
    hi = float(np.percentile(fhats, 100 - (100 - ci) / 2))
    return {"ci_lo": lo, "ci_hi": hi, "ci_width": hi - lo, "n_valid_boot": len(fhats)}


# ---------------------------------------------------------------------------
# decision rule (pre-registered, calibrated abstention)
# ---------------------------------------------------------------------------
def decide(f_point, ci_lo, ci_hi, dc: DecisionConfig):
    neg, mean = dc.negligible_at_or_below, dc.meaningful_at_or_above
    if ci_hi <= neg:
        return "NEGLIGIBLE_EV_CONTRIBUTION", f"CI [{ci_lo:.2f},{ci_hi:.2f}] entirely <= {neg}"
    if ci_lo >= mean:
        return "MEANINGFUL_EV_CONTRIBUTION", f"CI [{ci_lo:.2f},{ci_hi:.2f}] entirely >= {mean}"
    if ci_lo > neg and ci_hi < mean:
        return "INTERMEDIATE_EV_CONTRIBUTION", f"CI [{ci_lo:.2f},{ci_hi:.2f}] within ({neg},{mean})"
    return "INCONCLUSIVE_ABSTAIN", (f"CI [{ci_lo:.2f},{ci_hi:.2f}] straddles a decision "
                                    f"boundary -> more replicates needed")


# ---------------------------------------------------------------------------
# top-level: the one function the collaborator calls on real data
# ---------------------------------------------------------------------------
def estimate_f_ev(sample: SampleReads, cal: CalibrationStandards, *,
                  purity_pass: bool, qc: QCConfig = QCConfig(),
                  dc: DecisionConfig = DecisionConfig(), n_boot: int = 2000,
                  seed: int = 20261212) -> dict:
    """Run the full locked pipeline on one sample. Returns a result dict with the
    point estimate, calibration-aware CI, QC verdict and the pre-registered decision
    (or an abstention with reasons). Never returns a point call when QC fails or the
    CI straddles a decision boundary."""
    R = recovery_matrix(cal)
    passed, flags = run_qc(sample, cal, R, qc, purity_pass)
    out = {
        "pipeline": f"{PIPELINE_NAME} v{PIPELINE_VERSION}",
        "fingerprint": pipeline_fingerprint(),
        "qc_passed": passed, "qc_flags": flags,
        "recovery_matrix": None if R is None else R.tolist(),
    }
    if not passed:
        out.update({"decision": "ABSTAIN_QC_FAIL", "f_ev_point": None, "ci": None})
        return out
    f_point = f_ev_from_reads(sample, R)
    boot = bootstrap_ci(sample, cal, n_boot=n_boot, seed=seed)
    if boot is None or np.isnan(f_point):
        out.update({"decision": "ABSTAIN_UNSTABLE",
                    "reason": "bootstrap produced too many degenerate resamples",
                    "f_ev_point": None if np.isnan(f_point) else f_point, "ci": None})
        return out
    decision, reason = decide(f_point, boot["ci_lo"], boot["ci_hi"], dc)
    out.update({"f_ev_point": float(f_point), "ci": boot,
                "naive_f_ev_for_reference": naive_f_ev(sample),
                "decision": decision, "decision_reason": reason})
    return out


# ---------------------------------------------------------------------------
# integrity: hash the load-bearing source so a silent edit is detectable
# ---------------------------------------------------------------------------
def pipeline_fingerprint() -> str:
    """SHA-256 over the source of the load-bearing estimator functions + configs.
    A change to any of them changes the fingerprint; the lock doc records the
    expected value, so drift from the pre-registered pipeline is detectable."""
    objs = [QCConfig, DecisionConfig, recovery_matrix, unmix, f_ev_from_reads,
            naive_f_ev, run_qc, bootstrap_ci, decide, estimate_f_ev]
    src = "".join(inspect.getsource(o) for o in objs) + PIPELINE_VERSION
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
