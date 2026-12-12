"""Lock the target-verification specificity statistic + abundance-matched null.

The full Reyfman analysis depends on downloaded cohort data (ephemeral, like the
WP1/WP3 cohort analyses), so these tests pin the *pure* statistics on constructed
mean-expression frames: a node-specific gene is specific and beats the null; a
uniformly-expressed gene is not. This is what makes the verdict trustworthy.
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

_AN = os.path.join(os.path.dirname(__file__), "..", "analysis")


def _load():
    spec = importlib.util.spec_from_file_location(
        "p2_verify_target_reyfman", os.path.join(_AN, "p2_verify_target_reyfman.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p2_verify_target_reyfman"] = mod
    spec.loader.exec_module(mod)
    return mod


v = _load()


def _frame():
    # 7 nodes; build a mean-expression matrix with a known structure
    nodes = v.NODES
    rngl = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(400)]
    data = np.abs(rngl.normal(1.0, 0.3, size=(len(genes), len(nodes))))
    me = pd.DataFrame(data, index=genes, columns=nodes)
    # a perfectly AT1-specific gene
    me.loc["SPECIFIC"] = 0.0
    me.loc["SPECIFIC", "AT1"] = 5.0
    # a uniformly-expressed (non-specific) gene at a normal abundance
    me.loc["FLAT"] = 1.0
    return me


def test_specificity_is_fraction_in_node():
    me = _frame()
    assert abs(v.specificity(me, "SPECIFIC", "AT1") - 1.0) < 1e-9
    # flat gene: 1/7 across equal nodes
    assert abs(v.specificity(me, "FLAT", "AT1") - 1.0 / len(v.NODES)) < 1e-9


def test_specific_gene_beats_abundance_null():
    me = _frame()
    v.rng = np.random.default_rng(1)
    p = v.matched_null_p(me, "SPECIFIC", "AT1", n=500)
    assert p is not None and p <= 0.05


def test_flat_gene_does_not_beat_null():
    me = _frame()
    v.rng = np.random.default_rng(1)
    p = v.matched_null_p(me, "FLAT", "AT1", n=500)
    assert p is not None and p > 0.05


def test_specificity_none_for_absent_gene():
    me = _frame()
    assert v.specificity(me, "NOT_A_GENE", "AT1") is None
