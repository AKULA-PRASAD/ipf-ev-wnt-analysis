"""Lock the EV-fraction analysis pipeline's guarantees.

These tests freeze the pre-registered behaviour: the recovery/purity correction is
unbiased, the calibration-aware CI is wider than one that ignores calibration, the
QC gates abstain exactly when they should, the decision rule is as written, and the
source fingerprint has not drifted. If any of these break, the pipeline is no longer
the one that was pre-registered -- which is the whole point of locking it.
"""
import importlib.util
import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(__file__), "..", "src")
_AN = os.path.join(os.path.dirname(__file__), "..", "analysis")
sys.path.insert(0, _SRC)

# normal import so the frozen dataclasses have a single, registered module identity
from hdt_phase1 import ev_fraction_pipeline as pl  # noqa: E402


def _load(modname, path):
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod            # register before exec (dataclass needs it)
    spec.loader.exec_module(mod)
    return mod


# reuse the validated ground-truth generators from the lock harness
harness = _load("p2_lock_ev_fraction_pipeline",
                os.path.join(_AN, "p2_lock_ev_fraction_pipeline.py"))


# ---- EXPECTED fingerprint of the locked source (drift detector) -----------------
EXPECTED_FINGERPRINT = "6e2e784bd04377e1"


def _const(level, n):
    return np.full(n, float(level))


def test_fingerprint_has_not_drifted():
    """Any edit to the load-bearing estimator/config changes this. If it does, the
    lock doc + EXPECTED_FINGERPRINT must be updated as a NEW version, deliberately."""
    assert pl.pipeline_fingerprint() == EXPECTED_FINGERPRINT


def test_noiseless_unmixing_is_exact():
    """With zero noise and a known R, the corrected estimator returns the true f_EV."""
    f_true, A = 0.3, 29.0
    rec_ev, rec_sup, c_se, c_es = 0.6, 0.9, 0.2, 0.1
    a_ev, a_sup = f_true * A, (1 - f_true) * A
    ev = 1 + rec_ev * a_ev + c_se * a_sup
    sup = 1 + rec_sup * a_sup + c_es * a_ev
    sample = pl.SampleReads(base=_const(1, 5), ev=_const(ev, 5), sup=_const(sup, 5))
    R = np.array([[rec_ev, c_se], [c_es, rec_sup]])
    assert abs(pl.f_ev_from_reads(sample, R) - f_true) < 1e-9


def test_recovery_matrix_recovers_known_R():
    rec_ev, rec_sup, c_se, c_es, S = 0.6, 0.9, 0.2, 0.1, 19.0
    cal = pl.CalibrationStandards(
        ev_spike_input=_const(1 + S, 5), ev_spike_ev=_const(1 + rec_ev * S, 5),
        ev_spike_sup=_const(1 + c_es * S, 5), ev_spike_base=_const(1, 5),
        sup_spike_input=_const(1 + S, 5), sup_spike_sup=_const(1 + rec_sup * S, 5),
        sup_spike_ev=_const(1 + c_se * S, 5), sup_spike_base=_const(1, 5))
    R = pl.recovery_matrix(cal)
    assert np.allclose(R, [[rec_ev, c_se], [c_es, rec_sup]], atol=1e-9)


def test_corrected_estimator_beats_naive_under_recovery_loss():
    rng = np.random.default_rng(7)
    f_true = 0.25
    naive, corr = [], []
    for _ in range(300):
        s = harness.make_sample(f_true, 30.0, 0.3, 0.9, 0.15, 0.10, 0.2, 6, rng)
        cal = harness.make_calibration(0.3, 0.9, 0.15, 0.10, 20.0, 0.2, 6, rng)
        R = pl.recovery_matrix(cal)
        naive.append(pl.naive_f_ev(s))
        corr.append(pl.f_ev_from_reads(s, R))
    assert abs(np.nanmean(corr) - f_true) < abs(np.nanmean(naive) - f_true)
    assert abs(np.nanmean(corr) - f_true) < 0.03


def test_calibration_aware_ci_is_wider_than_ignoring_calibration():
    """The locked CI resamples calibration too, so it must be >= a fixed-R CI."""
    rng = np.random.default_rng(3)
    s = harness.make_sample(0.25, 30.0, 0.5, 0.9, 0.15, 0.10, 0.2, 8, rng)
    cal = harness.make_calibration(0.5, 0.9, 0.15, 0.10, 20.0, 0.2, 8, rng)
    aware = pl.bootstrap_ci(s, cal, n_boot=600, seed=11)
    ignore = harness._ci_ignoring_calibration(s, cal, 600, seed=11)
    assert aware["ci_width"] > (ignore[1] - ignore[0])


def test_abstains_on_ill_conditioned_calibration():
    rng = np.random.default_rng(1)
    s = harness.make_sample(0.25, 30.0, 0.5, 0.5, 0.45, 0.45, 0.2, 8, rng)
    cal = harness.make_calibration(0.5, 0.5, 0.45, 0.45, 20.0, 0.2, 8, rng)
    out = pl.estimate_f_ev(s, cal, purity_pass=True, n_boot=200, seed=1)
    assert out["decision"] == "ABSTAIN_QC_FAIL"
    assert any("ill_conditioned" in f for f in out["qc_flags"])


def test_abstains_on_low_recovery():
    rng = np.random.default_rng(2)
    s = harness.make_sample(0.25, 30.0, 0.1, 0.9, 0.1, 0.08, 0.2, 8, rng)
    cal = harness.make_calibration(0.1, 0.9, 0.1, 0.08, 20.0, 0.2, 8, rng)
    out = pl.estimate_f_ev(s, cal, purity_pass=True, n_boot=200, seed=2)
    assert out["decision"] == "ABSTAIN_QC_FAIL"
    assert any("recovery_below_floor" in f for f in out["qc_flags"])


def test_abstains_on_purity_failure():
    rng = np.random.default_rng(4)
    s = harness.make_sample(0.25, 30.0, 0.7, 0.9, 0.1, 0.08, 0.2, 8, rng)
    cal = harness.make_calibration(0.7, 0.9, 0.1, 0.08, 20.0, 0.2, 8, rng)
    out = pl.estimate_f_ev(s, cal, purity_pass=False, n_boot=200, seed=4)
    assert out["decision"] == "ABSTAIN_QC_FAIL"
    assert any("purity_gate_failed" in f for f in out["qc_flags"])


def test_returns_decisive_call_on_clean_strong_signal():
    rng = np.random.default_rng(5)
    s = harness.make_sample(0.50, 30.0, 0.7, 0.9, 0.1, 0.08, 0.2, 8, rng)
    cal = harness.make_calibration(0.7, 0.9, 0.1, 0.08, 20.0, 0.2, 8, rng)
    out = pl.estimate_f_ev(s, cal, purity_pass=True, n_boot=800, seed=777)
    assert out["decision"] == "MEANINGFUL_EV_CONTRIBUTION"


def test_decision_rule_is_as_written():
    dc = pl.DecisionConfig()
    assert pl.decide(0.50, 0.35, 0.60, dc)[0] == "MEANINGFUL_EV_CONTRIBUTION"
    assert pl.decide(0.05, 0.01, 0.08, dc)[0] == "NEGLIGIBLE_EV_CONTRIBUTION"
    assert pl.decide(0.20, 0.15, 0.28, dc)[0] == "INTERMEDIATE_EV_CONTRIBUTION"
    assert pl.decide(0.28, 0.22, 0.35, dc)[0] == "INCONCLUSIVE_ABSTAIN"  # straddles 0.30
    assert pl.decide(0.11, 0.06, 0.16, dc)[0] == "INCONCLUSIVE_ABSTAIN"  # straddles 0.10


def test_determinism_same_seed_same_ci():
    rng = np.random.default_rng(9)
    s = harness.make_sample(0.3, 30.0, 0.6, 0.9, 0.12, 0.1, 0.2, 8, rng)
    cal = harness.make_calibration(0.6, 0.9, 0.12, 0.1, 20.0, 0.2, 8, rng)
    a = pl.bootstrap_ci(s, cal, n_boot=400, seed=42)
    b = pl.bootstrap_ci(s, cal, n_boot=400, seed=42)
    assert a == b
