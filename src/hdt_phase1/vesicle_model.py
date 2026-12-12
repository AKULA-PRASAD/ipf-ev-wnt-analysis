"""
Minimal vesicle-transfer model of donor -> recipient functional cargo delivery.

This encodes the causal chain of vesicle-borne cargo delivery and the
delivery-versus-surface degeneracy, in a form small enough to analyse
exactly for structural identifiability.

Biology being modelled
-----------------------
Donor cells shed extracellular vesicles (EVs). The EVs disperse in a niche
volume, are taken up by recipient cells, and a fraction of the cargo they
carry escapes the endosome to act functionally in the recipient cytosol. A
downstream reporter in the recipient reads out the functional cargo level.

A *parallel* route is included: the vesicle (or its surface ligand) can engage
a recipient surface receptor and drive the same readout WITHOUT any cytosolic
delivery. This is the surface-route scenario -- the possibility that the
observed response is not vesicle *delivery* at all.

Free (unknown) parameters
--------------------------
    q      EV release rate per donor cell          [particles / cell / h]
    c      cargo copies per particle               [copies / particle]
    kup    uptake coefficient                      [volume / cell / h]
    eta    functional delivery efficiency          [dimensionless, 0..1]
    gsurf  surface-signalling gain (world C)        [readout / (particle flux)]

Fixed / independently-known experimental constants
--------------------------------------------------
    Nd      donor cell count
    Nr      recipient cell count
    V       niche volume
    kclear  EV clearance / degradation rate         [1/h]
    kdeg    intracellular cargo degradation rate     [1/h]
    alpha   reporter scale (readout per cargo molecule)

Steady state
------------
    E_ss = q*Nd / (V * (kclear + kup*Nr))                      (EV concentration)
    X_ss = eta * c * kup * E_ss / kdeg                          (delivered cargo / recipient)
    S_ss = gsurf * kup * E_ss                                   (surface route)
    y    = alpha * (X_ss + S_ss)                                (recipient readout)

The point of the model is NOT to be quantitatively complete. It is to be the
*simplest* model in which the question "can we separate vesicle-mediated from
soluble/surface signalling, and can we pin the delivery parameters?" has a
clean, provable answer. If identifiability already fails here, it fails for
every richer model that contains this one as a special case.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np


# ---- fixed experimental constants (order-of-magnitude placeholders) ----------
# These are treated as KNOWN in the identifiability analysis. Their nominal
# values only set the scale of simulated data; the identifiability *structure*
# does not depend on them.
@dataclass(frozen=True)
class FixedConstants:
    Nd: float = 1.0e3        # donor cells in the niche
    Nr: float = 1.0e2        # recipient cells
    V: float = 1.0e-3        # niche volume (arbitrary consistent units)
    kclear: float = 1.0      # EV clearance rate [1/h]
    kdeg: float = 0.5        # intracellular cargo degradation [1/h]
    alpha: float = 1.0       # reporter scale

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


# Free-parameter names, in canonical order.
FREE_PARAMS = ("q", "c", "kup", "eta", "gsurf")

# A nominal "world" used to generate synthetic data.
NOMINAL = {
    "q": 1.0e2,     # particles / cell / h
    "c": 1.0e1,     # copies / particle
    "kup": 1.0e-3,  # volume / cell / h
    "eta": 1.0e-1,  # 10% functional delivery
    "gsurf": 0.0,   # delivery-only world (worlds A/B); set >0 for world C
}


def ev_concentration(p: Dict[str, float], k: FixedConstants) -> float:
    """Steady-state extracellular EV concentration E_ss."""
    return p["q"] * k.Nd / (k.V * (k.kclear + p["kup"] * k.Nr))


def delivered_cargo(p: Dict[str, float], k: FixedConstants) -> float:
    """Steady-state functional cytosolic cargo per recipient cell X_ss."""
    E = ev_concentration(p, k)
    return p["eta"] * p["c"] * p["kup"] * E / k.kdeg


def surface_signal(p: Dict[str, float], k: FixedConstants) -> float:
    """Steady-state surface-route contribution S_ss (world C)."""
    E = ev_concentration(p, k)
    return p["gsurf"] * p["kup"] * E


def readout(p: Dict[str, float], k: FixedConstants) -> float:
    """Recipient readout y = alpha*(X_ss + S_ss)."""
    return k.alpha * (delivered_cargo(p, k) + surface_signal(p, k))


# ---- the lumped, identifiable group -----------------------------------------
def readout_panel(p: Dict[str, float], k: FixedConstants, Nd_grid: np.ndarray) -> np.ndarray:
    """
    Steady-state readout across a panel of donor-dose conditions (Nd varied).

    A titration experiment: the same niche run at several donor-cell loadings.
    Vectorised and analytic (no ODE), so it is fast enough to profile. The
    product degeneracy is preserved across all conditions, which is exactly why
    more conditions do not rescue identifiability of the individual factors.
    """
    E = p["q"] * Nd_grid / (k.V * (k.kclear + p["kup"] * k.Nr))
    X = p["eta"] * p["c"] * p["kup"] * E / k.kdeg
    S = p["gsurf"] * p["kup"] * E
    return k.alpha * (X + S)


def lumped_product(p: Dict[str, float]) -> float:
    """
    The combination that the recipient readout actually constrains in the
    delivery-only regime: Pi = q * c * kup * eta.

    Scenarios A and B are two different (q,c,kup,eta) tuples
    with the *same* Pi, hence the same readout.
    """
    return p["q"] * p["c"] * p["kup"] * p["eta"]


def dynamic_rhs(t, state, p: Dict[str, float], k: FixedConstants):
    """
    Transient ODE form, for the profile-likelihood time course.
    state = [E, X]. Donor shedding switched on at t=0.
    """
    E, X = state
    dE = p["q"] * k.Nd / k.V - (k.kclear + p["kup"] * k.Nr) * E
    dX = p["eta"] * p["c"] * p["kup"] * E - k.kdeg * X
    return [dE, dX]


def simulate_timecourse(p: Dict[str, float], k: FixedConstants, t_grid: np.ndarray):
    """Readout time course y(t) (surface route added algebraically to X)."""
    from scipy.integrate import solve_ivp

    sol = solve_ivp(
        dynamic_rhs, (float(t_grid[0]), float(t_grid[-1])), [0.0, 0.0],
        t_eval=t_grid, args=(p, k), rtol=1e-9, atol=1e-12, method="LSODA",
    )
    E = sol.y[0]
    X = sol.y[1]
    S = p["gsurf"] * p["kup"] * E
    return k.alpha * (X + S)
