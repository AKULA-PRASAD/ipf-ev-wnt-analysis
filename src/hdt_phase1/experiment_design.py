"""
Phase-2 in-silico experiment design for the vesicle-transfer channel.

Builds on `vesicle_model.py` (same physics) and adds:
  (1) measurement models for the four shopping-list assays, with
      literature-anchored noise -- in particular an eta-reporter model with a
      background term, because the functional cytosolic-delivery signal is
      comparable to background (Bonsergent 2021; CROSS-FIRE; CD63-BlaM).
  (2) a perturbation operator for the three world-C arms (EV depletion,
      cargo neutralisation, receptor blockade), each PARTIAL and variable
      (GW4869 ~35-50%, Rab27a KD ~50%+; research C).

Nothing here is fit to real data. It answers an information-content question:
given these assays at a stated precision, can the eta-vs-gsurf wall be resolved,
and can the three arms discriminate the delivery vs surface world?

Key design decision (from the Phase-1 proof): with q, c, kup, E all known, the
recipient readout still constrains only the single combination
    (eta * c / kdeg + gsurf)
so eta and gsurf trade off along a line. The functional cytosolic-delivery
reporter adds a delivery-SPECIFIC observable
    X_ss = eta * c * kup * E / kdeg
which is the one measurement that separates them -- IF its precision and
signal-to-background are good enough. That "if" is what we quantify.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .vesicle_model import FixedConstants, ev_concentration, delivered_cargo, surface_signal


# ----------------------------------------------------------------------------
# Observable (noise-free) values for each assay, given parameters p.
# ----------------------------------------------------------------------------
def observables(p: Dict[str, float], k: FixedConstants) -> Dict[str, float]:
    """Noise-free observable value for every assay the design can include."""
    E = ev_concentration(p, k)
    X = delivered_cargo(p, k)          # delivery-specific (eta reporter target)
    S = surface_signal(p, k)           # surface route
    y = k.alpha * (X + S)              # total recipient readout
    return {
        "readout": y,        # total response (delivery + surface)
        "E": E,              # EV concentration  (NTA)       -> q group
        "c": p["c"],         # cargo per particle (single-particle counting)
        "kup": p["kup"],     # uptake coefficient (labelled uptake)
        "X_eta": X,          # functional cytosolic delivery (eta reporter)
    }


# ----------------------------------------------------------------------------
# eta-reporter effective precision with background subtraction.
# ----------------------------------------------------------------------------
def eta_reporter_rel_sd(cv: float, snr: float, n: int) -> float:
    """
    Relative standard error on the delivery signal X from a functional reporter
    that measures (X + B) and a background-only control B separately, each with
    multiplicative CV `cv`, where SNR = X / B.

    X_hat = (X+B) - B ;  Var = cv^2 [ (X+B)^2 + B^2 ].
    With B = X/snr:  rel_sd = cv * sqrt( (1 + 1/snr)^2 + 1/snr^2 ) / sqrt(n).

    snr -> inf  : rel_sd -> cv/sqrt(n)        (clean reporter)
    snr small   : rel_sd -> cv*sqrt(2)/snr/sqrt(n)  (signal buried in background)

    This is the mechanism by which a near-background reporter (research B:
    functional delivery ~0.02-0.3% of cells) can fail to pin eta at ANY n.
    """
    inv = 1.0 / snr
    return cv * np.sqrt((1.0 + inv) ** 2 + inv ** 2) / np.sqrt(n)


# ----------------------------------------------------------------------------
# A design: which assays are included, at what relative precision (sigma in log
# space ~ relative SD), with how many replicates. The eta assay carries SNR.
# ----------------------------------------------------------------------------
@dataclass
class AssaySpec:
    include: bool = True
    cv: float = 0.10     # multiplicative CV of a single measurement
    n: int = 3           # biological replicates


@dataclass
class Design:
    readout: AssaySpec
    E: AssaySpec
    c: AssaySpec
    kup: AssaySpec
    X_eta: AssaySpec
    eta_snr: float = 10.0   # signal-to-background of the eta reporter

    def sigma_log(self, name: str) -> Optional[float]:
        spec: AssaySpec = getattr(self, name)
        if not spec.include:
            return None
        if name == "X_eta":
            return eta_reporter_rel_sd(spec.cv, self.eta_snr, spec.n)
        return spec.cv / np.sqrt(spec.n)


PNAMES: List[str] = ["q", "c", "kup", "eta", "gsurf"]


# ----------------------------------------------------------------------------
# Fisher Information (local) for the identifiability sweep.
# Parameters profiled in a mix of log (positive, multiplicative) coordinates;
# gsurf can be ~0 so it is handled in linear coordinate.
# ----------------------------------------------------------------------------
def _obs_vector(theta: np.ndarray, k: FixedConstants, names: List[str]) -> np.ndarray:
    """Return included observables (log for positive ones, linear for gsurf route)."""
    p = {"q": theta[0], "c": theta[1], "kup": theta[2], "eta": theta[3], "gsurf": theta[4]}
    o = observables(p, k)
    vals = []
    for nm in names:
        vals.append(o[nm])
    return np.array(vals)


def fisher_information(p_true: Dict[str, float], k: FixedConstants,
                       design: Design) -> (np.ndarray, List[str]):
    """
    Local FIM in log-parameter coordinates for q,c,kup,eta and LINEAR for gsurf.
    Observables use log residuals (relative noise), consistent with sigma_log.
    Returns (FIM 5x5, included observable names).
    """
    theta0 = np.array([p_true[n] for n in PNAMES], dtype=float)
    names = [nm for nm in ["readout", "E", "c", "kup", "X_eta"]
             if getattr(design, nm).include]
    sig = np.array([design.sigma_log(nm) for nm in names])

    # Jacobian d log(obs) / d coord, coord = [ln q, ln c, ln kup, ln eta, gsurf]
    base = _obs_vector(theta0, k, names)
    J = np.zeros((len(names), 5))
    for j in range(5):
        step = theta0.copy()
        if j < 4:  # log coordinate: perturb multiplicatively
            h = 1e-5
            step[j] = theta0[j] * np.exp(h)
            d_coord = h
        else:      # gsurf linear coordinate
            h = max(1e-8, abs(theta0[j]) * 1e-5) if theta0[j] != 0 else 1e-8
            step[j] = theta0[j] + h
            d_coord = h
        pert = _obs_vector(step, k, names)
        J[:, j] = (np.log(np.maximum(pert, 1e-300)) - np.log(np.maximum(base, 1e-300))) / d_coord

    W = np.diag(1.0 / sig ** 2)
    FIM = J.T @ W @ J
    return FIM, names


def eta_ci_factor_from_fim(FIM: np.ndarray) -> float:
    """
    95% CI multiplicative factor on eta from the local FIM.
    eta is coordinate index 3 (log). Returns exp(2*1.96*sd_logeta); inf if singular.
    """
    # pseudo-inverse guard: if FIM is rank-deficient, eta variance -> inf
    try:
        cov = np.linalg.inv(FIM)
    except np.linalg.LinAlgError:
        return np.inf
    var = cov[3, 3]
    if not np.isfinite(var) or var <= 0:
        return np.inf
    sd = np.sqrt(var)
    if sd > 50:  # effectively unidentifiable
        return np.inf
    return float(np.exp(2 * 1.96 * sd))


# ----------------------------------------------------------------------------
# World-C perturbation arms (model-discrimination design).
# Response R = delivery D + surface Sresp, each proportional to EV level E.
#   EV depletion  (eff d): E -> (1-d) E          -> scales BOTH D and Sresp
#   cargo neutral (eff a): D -> (1-a) D          -> kills delivery only
#   receptor block(eff b): Sresp -> (1-b) Sresp  -> kills surface only
# World is set by (fD, fS) = fraction of baseline response from delivery vs surface.
# ----------------------------------------------------------------------------
ARMS = ["baseline", "ev_depletion", "cargo_neutral", "receptor_block"]


def arm_response(fD: float, fS: float, arm: str,
                 d_eff: float, a_eff: float, b_eff: float) -> float:
    """Expected response (relative to baseline=1) of a world (fD,fS) under an arm."""
    D, S = fD, fS
    if arm == "baseline":
        return D + S
    if arm == "ev_depletion":
        return (1 - d_eff) * D + (1 - d_eff) * S
    if arm == "cargo_neutral":
        return (1 - a_eff) * D + S
    if arm == "receptor_block":
        return D + (1 - b_eff) * S
    raise ValueError(arm)


def world_response_vector(fD: float, fS: float,
                          d_eff: float, a_eff: float, b_eff: float) -> np.ndarray:
    return np.array([arm_response(fD, fS, arm, d_eff, a_eff, b_eff) for arm in ARMS])
