"""Lock the Phase-2 in-silico experiment-design claims (fast, FIM-based)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hdt_phase1.vesicle_model import FixedConstants, surface_signal, delivered_cargo
from hdt_phase1.experiment_design import (
    Design, AssaySpec, fisher_information, eta_ci_factor_from_fim,
    eta_reporter_rel_sd, world_response_vector,
)

K = FixedConstants(kclear=50.0)
TRUE = {"q": 1.0e2, "c": 1.0e1, "kup": 1.0e-3, "eta": 1.0e-1, "gsurf": 0.0}
# surface == delivery at truth (hard separation case)
TRUE["gsurf"] = float(delivered_cargo(TRUE, K) / surface_signal({**TRUE, "gsurf": 1.0}, K))


def _full(eta_cv, snr, n):
    return Design(
        readout=AssaySpec(True, 0.10, 3), E=AssaySpec(True, 0.10, 3),
        c=AssaySpec(True, 0.10, 3), kup=AssaySpec(True, 0.10, 3),
        X_eta=AssaySpec(True, eta_cv, n), eta_snr=snr,
    )


def test_readout_only_is_the_wall():
    """Readout alone cannot identify eta (FIM singular -> CI infinite)."""
    d = Design(readout=AssaySpec(True, 0.10, 3), E=AssaySpec(False),
               c=AssaySpec(False), kup=AssaySpec(False), X_eta=AssaySpec(False))
    FIM, _ = fisher_information(TRUE, K, d)
    assert eta_ci_factor_from_fim(FIM) == np.inf


def test_no_eta_reporter_still_unidentifiable():
    """q,c,kup,E known but no eta reporter: eta vs gsurf still degenerate."""
    d = _full(0.1, 10, 3)
    d.X_eta.include = False
    FIM, _ = fisher_information(TRUE, K, d)
    assert eta_ci_factor_from_fim(FIM) == np.inf


def test_good_reporter_resolves_eta():
    """A high-SNR reporter collapses the eta CI below the 3x GO threshold."""
    FIM, _ = fisher_information(TRUE, K, _full(0.10, 30.0, 3))
    f = eta_ci_factor_from_fim(FIM)
    assert np.isfinite(f) and f < 3.0


def test_near_background_noisy_reporter_fails():
    """A realistic near-background reporter (low SNR AND high CV, like the
    contested single-cell CD63-type assays) fails; a high-SNR moderate-CV
    reporter (bulk content-release) passes. It is the COMBINATION that is fatal."""
    bad = eta_ci_factor_from_fim(fisher_information(TRUE, K, _full(0.50, 0.3, 3))[0])
    good = eta_ci_factor_from_fim(fisher_information(TRUE, K, _full(0.30, 3.0, 3))[0])
    assert bad > 10.0           # deep NO-GO
    assert good < 3.0           # GO


def test_rel_sd_monotone():
    """eta-reporter error grows as SNR falls and shrinks with replicates."""
    assert eta_reporter_rel_sd(0.2, 0.3, 3) > eta_reporter_rel_sd(0.2, 30.0, 3)
    assert eta_reporter_rel_sd(0.2, 3.0, 10) < eta_reporter_rel_sd(0.2, 3.0, 1)


def test_world_arms_have_distinct_signatures():
    """Delivery vs surface worlds differ in WHICH arm drops (identifiable structure)."""
    d = s = b = 0.8
    deliv = world_response_vector(1.0, 0.0, d, s, b)   # [base, ev, cargo, receptor]
    surf = world_response_vector(0.0, 1.0, d, s, b)
    # delivery: cargo arm drops, receptor arm does not
    assert deliv[2] < deliv[0] - 1e-6 and abs(deliv[3] - deliv[0]) < 1e-6
    # surface: receptor arm drops, cargo arm does not
    assert surf[3] < surf[0] - 1e-6 and abs(surf[2] - surf[0]) < 1e-6
