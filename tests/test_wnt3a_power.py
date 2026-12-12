"""Lock the WNT3A EV-borne-fraction power-run claims."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import importlib.util

spec = importlib.util.spec_from_file_location(
    "wnt3a_power", os.path.join(os.path.dirname(__file__), "..", "analysis", "p2_wp3_wnt3a_power.py"))
wp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wp)


def test_null_false_positive_rate_controlled():
    """f_EV = 0 -> detection power is just the ~5% false-positive rate."""
    p = wp.power_point(0.0, 30.0, 0.2, 10, n_exp=400)
    assert p["detect_power"] < 0.15


def test_detection_is_well_powered_at_literature_fraction():
    """f_EV=0.25 with a decent reporter is detected with high power at modest n."""
    p = wp.power_point(0.25, 30.0, 0.2, 10, n_exp=400)
    assert p["detect_power"] >= 0.8


def test_low_recovery_biases_estimate_down():
    """Poor EV recovery makes the fraction look smaller than it is."""
    p = wp.power_point(0.25, 30.0, 0.2, 10, n_exp=400, rec_ev=0.3, rec_sup=0.9)
    assert p["f_hat_median"] < 0.25 - 0.05


def test_cross_contamination_biases_estimate_up():
    """Soluble Wnt mis-sorted into the EV pellet inflates the fraction."""
    p = wp.power_point(0.25, 30.0, 0.2, 10, n_exp=400, cross=0.3)
    assert p["f_hat_median"] > 0.25 + 0.03


def test_bias_can_exceed_statistical_ci():
    """The headline: systematic recovery/purity bias exceeds the variance CI."""
    biased = wp.power_point(0.25, 30.0, 0.2, 10, n_exp=400, rec_ev=0.3, rec_sup=0.9)
    clean = wp.power_point(0.25, 30.0, 0.2, 10, n_exp=400)
    assert abs(biased["f_hat_median"] - 0.25) > clean["f_hat_ci_width"]
