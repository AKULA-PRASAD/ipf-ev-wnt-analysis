"""Lock the P2-WP3b co-primary (WNT3A + WNT5A) power-run claims.

These tests encode the decision-relevant findings so they cannot silently drift:
  * WNT3A (canonical TOPFlash) detection is cheap (n<=10).
  * WNT5A (non-canonical ATF2-luc) is much harder -> needs n>10.
  * WNT5A proliferation readout is too weak to estimate a fraction.
  * Detection power rises with readout fold and with the true EV fraction,
    which is WHY WNT5A (small fraction + low fold) is the binding ligand.
"""
import importlib.util
import os

import numpy as np

_AN = os.path.join(os.path.dirname(__file__), "..", "analysis")


def _load(modname, filename):
    spec = importlib.util.spec_from_file_location(modname, os.path.join(_AN, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# load the WNT3A machinery first, then the co-primary module (which imports it)
_w3 = _load("p2_wp3_wnt3a_power", "p2_wp3_wnt3a_power.py")


def _fresh():
    """Reload co-primary module with a fixed RNG for deterministic assertions."""
    cp = _load("p2_wp3b_coprimary_power", "p2_wp3b_coprimary_power.py")
    cp.w3.rng = np.random.default_rng(12345)
    return cp


def test_wnt3a_detection_is_cheap():
    cp = _fresh()
    rn = cp.required_n(0.25, 30.0, 0.20)   # canonical central profile
    assert rn["n"] is not None and rn["n"] <= 10


def test_wnt5a_reporter_is_harder_than_wnt3a():
    """Non-canonical low-fold readout + small EV fraction needs many more replicates."""
    cp = _fresh()
    rn = cp.required_n(0.12, 3.0, 0.25)    # ATF2-luc central profile
    assert rn["n"] is None or rn["n"] > 10


def test_wnt5a_proliferation_readout_too_weak_for_a_fraction():
    """fold ~1.5 cannot hit detection+precision even at the top of the n grid."""
    cp = _fresh()
    rn = cp.required_n(0.12, 1.5, 0.25)
    assert rn["n"] is None


def test_detection_power_increases_with_fold():
    cp = _fresh()
    low = cp.power_point(0.12, 2.0, 0.25, 10, n_exp=400)["detect_power"]
    high = cp.power_point(0.12, 30.0, 0.25, 10, n_exp=400)["detect_power"]
    assert high > low


def test_smaller_fraction_is_harder_to_detect():
    """At a fixed readout, a smaller true EV fraction lowers detection power --
    this is why WNT5A's minor EV fraction is the binding constraint."""
    cp = _fresh()
    small = cp.power_point(0.05, 3.0, 0.25, 10, n_exp=400)["detect_power"]
    big = cp.power_point(0.25, 3.0, 0.25, 10, n_exp=400)["detect_power"]
    assert big > small


def test_null_false_positive_controlled_both_readouts():
    cp = _fresh()
    assert cp.power_point(0.0, 3.0, 0.25, 10, n_exp=400)["detect_power"] < 0.15
