"""
Tests that lock the identifiability claims the Phase 1 proof rests on.

These are not numerical-accuracy tests; they assert the *structural* facts:
worlds A and B are observationally identical, and world C (surface) can mimic a
delivery world. If a future model change breaks these, the proof's premise has
changed and the doc must be revisited.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hdt_phase1.vesicle_model import (  # noqa: E402
    FixedConstants, NOMINAL, readout, readout_panel, lumped_product,
    delivered_cargo, surface_signal,
)

K = FixedConstants(kclear=50.0)  # kup*Nr << kclear: exact product regime


def test_worlds_A_and_B_identical_readout():
    """Many-vesicles-light-load-efficient vs few-heavy-inefficient: same readout."""
    world_A = {"q": 1.0e3, "c": 1.0e0, "kup": 1.0e-3, "eta": 1.0, "gsurf": 0.0}
    # world B: same product, redistributed
    world_B = {"q": 1.0e1, "c": 1.0e2, "kup": 1.0e-3, "eta": 1.0, "gsurf": 0.0}
    assert np.isclose(lumped_product(world_A), lumped_product(world_B))
    yA, yB = readout(world_A, K), readout(world_B, K)
    assert np.isclose(yA, yB, rtol=1e-9), (yA, yB)


def test_world_C_mimics_delivery():
    """Pure surface signalling (eta=0) can reproduce a delivery world's readout."""
    deliv = {"q": 1.0e2, "c": 1.0e1, "kup": 1.0e-3, "eta": 1.0e-1, "gsurf": 0.0}
    y_target = readout(deliv, K)
    assert delivered_cargo(deliv, K) > 0 and surface_signal(deliv, K) == 0.0

    # choose gsurf so a zero-delivery world matches y_target exactly
    surf = {"q": 1.0e2, "c": 1.0e1, "kup": 1.0e-3, "eta": 0.0, "gsurf": None}
    E = readout({**surf, "gsurf": 0.0}, K)  # readout is 0 when eta=0,gsurf=0
    assert E == 0.0
    # solve gsurf: y = alpha*gsurf*kup*E_ss  -> gsurf = y_target/(alpha*kup*E_ss)
    from hdt_phase1.vesicle_model import ev_concentration
    Ess = ev_concentration(surf | {"gsurf": 0.0}, K)
    gsurf = y_target / (K.alpha * surf["kup"] * Ess)
    surf["gsurf"] = gsurf
    assert np.isclose(readout(surf, K), y_target, rtol=1e-9)
    assert delivered_cargo(surf, K) == 0.0  # zero cytosolic delivery, same readout


def test_readout_scales_with_product_only():
    """In the exact regime, readout depends on (q,c,kup,eta) only via product."""
    base = dict(NOMINAL)
    y0 = readout(base, K)
    scaled = dict(base)
    scaled["q"] *= 7.0
    scaled["c"] /= 7.0  # product preserved
    assert np.isclose(readout(scaled, K), y0, rtol=1e-9)


def test_panel_matches_pointwise():
    p = dict(NOMINAL)
    Nd_grid = np.logspace(2, 4, 5)
    panel = readout_panel(p, K, Nd_grid)
    for i, nd in enumerate(Nd_grid):
        Ki = FixedConstants(Nd=float(nd), kclear=K.kclear)
        assert np.isclose(panel[i], readout(p, Ki), rtol=1e-9)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
