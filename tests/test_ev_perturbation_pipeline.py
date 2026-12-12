"""Lock the EV-vs-soluble PERTURBATION pipeline's guarantees (causal counterpart)."""
import importlib.util
import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(__file__), "..", "src")
_AN = os.path.join(os.path.dirname(__file__), "..", "analysis")
sys.path.insert(0, _SRC)

from hdt_phase1 import ev_perturbation_pipeline as pp  # noqa: E402


def _load(modname, path):
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


harness = _load("p2_lock_ev_perturbation_pipeline",
                os.path.join(_AN, "p2_lock_ev_perturbation_pipeline.py"))

EXPECTED_FINGERPRINT = "308e17c87b93f327"


def _const(level, n):
    return np.full(n, float(level))


def test_fingerprint_has_not_drifted():
    assert pp.pipeline_fingerprint() == EXPECTED_FINGERPRINT


def test_depletion_efficiency_is_one_minus_ratio():
    cal = pp.DepletionCalibration(ev_quant_baseline=_const(10, 5),
                                  ev_quant_depleted=_const(3, 5))
    assert abs(pp.depletion_efficiency(cal) - 0.7) < 1e-9


def test_noiseless_causal_estimate_is_exact():
    f_true, A, d = 0.4, 20.0, 0.6
    base = 1 + A
    evdep = 1 + A * (1 - d * f_true)
    reads = pp.ArmReads(baseline=_const(base, 5), ev_depletion=_const(evdep, 5),
                        ligand_neutral=_const(1.0, 5), receptor_block=_const(1.0, 5),
                        floor=_const(1.0, 5))
    assert abs(pp.f_ev_causal(reads, d) - f_true) < 1e-9


def test_corrected_beats_naive_under_partial_depletion():
    rng = np.random.default_rng(3)
    f_true = 0.30
    naive, corr = [], []
    for _ in range(400):
        arms = harness.make_arms(f_true, 20.0, 0.5, 0.9, 0.9, 0.15, 8, rng)
        cal = harness.make_depcal(0.5, 0.1, 6, rng)
        d = pp.depletion_efficiency(cal)
        naive.append(pp.naive_f_ev_causal(arms))
        corr.append(pp.f_ev_causal(arms, d))
    assert abs(np.nanmean(corr) - f_true) < abs(np.nanmean(naive) - f_true)
    assert abs(np.nanmean(corr) - f_true) < 0.03


def test_calibration_aware_ci_wider_when_d_is_noisy():
    rng = np.random.default_rng(4)
    arms = harness.make_arms(0.3, 20.0, 0.5, 0.9, 0.9, 0.15, 8, rng)
    cal = harness.make_depcal(0.5, 0.35, 3, rng)   # noisy d-calibration
    aware = pp.bootstrap_ci(arms, cal, n_boot=600, seed=11)
    ignore = harness._ci_ignoring_depcal(arms, cal, 600, seed=11)
    assert aware["ci_width"] > (ignore[1] - ignore[0])


def test_abstains_when_not_ligand_dependent():
    rng = np.random.default_rng(1)
    arms = harness.make_arms(0.5, 20.0, 0.8, 0.1, 0.9, 0.12, 12, rng)  # neutralization fails
    cal = harness.make_depcal(0.8, 0.1, 12, rng)
    out = pp.estimate(arms, cal, n_boot=300, seed=1)
    assert out["decision"] == "ABSTAIN_QC_FAIL"
    assert any("not_ligand_dependent" in f for f in out["qc_flags"])


def test_abstains_when_depletion_too_weak():
    rng = np.random.default_rng(2)
    arms = harness.make_arms(0.5, 20.0, 0.15, 0.9, 0.9, 0.12, 12, rng)
    cal = harness.make_depcal(0.15, 0.1, 12, rng)
    out = pp.estimate(arms, cal, n_boot=300, seed=2)
    assert out["decision"] == "ABSTAIN_QC_FAIL"
    assert any("depletion_too_weak" in f for f in out["qc_flags"])


def test_returns_meaningful_on_clean_strong_signal():
    rng = np.random.default_rng(5)
    arms = harness.make_arms(0.55, 20.0, 0.8, 0.9, 0.9, 0.12, 12, rng)
    cal = harness.make_depcal(0.8, 0.1, 12, rng)
    out = pp.estimate(arms, cal, n_boot=800, seed=777)
    assert out["decision"] == "MEANINGFUL_EV_DEPENDENCE"


def test_decision_rule_as_written():
    dc = pp.DecisionConfig()
    assert pp.decide(0.35, 0.60, dc)[0] == "MEANINGFUL_EV_DEPENDENCE"
    assert pp.decide(0.01, 0.08, dc)[0] == "NEGLIGIBLE_EV_DEPENDENCE"
    assert pp.decide(0.15, 0.28, dc)[0] == "INTERMEDIATE_EV_DEPENDENCE"
    assert pp.decide(0.22, 0.35, dc)[0] == "INCONCLUSIVE_ABSTAIN"


def test_concordance_detects_overlap_and_disagreement():
    a = {"ci_lo": 0.2, "ci_hi": 0.4}
    b_overlap = {"ci_lo": 0.3, "ci_hi": 0.5}
    b_disagree = {"ci_lo": 0.6, "ci_hi": 0.8}
    assert pp.concordance(a, b_overlap)["overlap"] is True
    assert pp.concordance(a, b_disagree)["overlap"] is False


def test_determinism_same_seed_same_ci():
    rng = np.random.default_rng(9)
    arms = harness.make_arms(0.3, 20.0, 0.6, 0.9, 0.9, 0.15, 10, rng)
    cal = harness.make_depcal(0.6, 0.1, 10, rng)
    assert pp.bootstrap_ci(arms, cal, n_boot=400, seed=42) == \
        pp.bootstrap_ci(arms, cal, n_boot=400, seed=42)
