"""
WP4 coupled cell+tissue mechanistic model of the IPF alveolar niche.

A minimal, literature-grounded dynamical system coupling epithelial fate
(AT2 -> KRT8+ transitional T -> {AT1 resolution | KRT17+ aberrant basaloid AB}),
the fibroblast->myofibroblast axis, profibrotic (SPP1+) macrophages, a diffusible
profibrotic signal S (TGF-beta-like), and ECM mechanical feedback.

The regeneration-vs-fibrosis fork at T is signal-gated: high S impairs resolution
(T->AT1) and drives arrest (T->AB). AB and macrophages produce S; S activates
myofibroblasts; myofibroblasts deposit ECM; ECM amplifies S and recruits
macrophages -> the self-reinforcing fibrotic niche.

State: [AT2, T, AB, AT1, MyoF, Mac, S, ECM]   (F = F0 - MyoF, conserved mesenchyme)
Anchors: Strunz 2020 (Krt8+ ADI); Kobayashi 2020 (PATS); Reyfman 2019 (SPP1 macro);
Adams/Habermann 2020 (aberrant basaloid). See docs/WP4_scoping_brief.md.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp

STATE = ["AT2", "T", "AB", "AT1", "MyoF", "Mac", "S", "ECM"]

DEFAULTS = dict(
    # epithelial
    p_at2=1.0, s_at2=0.10, K_epi=1.0, d_at2=0.05,   # s_at2: basal progenitor reserve
    k_inj=1.0, c_s_inj=0.5,
    r0=2.0, c_res_s=10.0,         # S impairs resolution (T->AT1)
    a0=2.5, Ks=2.0,               # S drives arrest (T->AB)
    d_T=0.10, d_AT1=0.10, d_AB=0.20,
    # mesenchymal (F0 = total mesenchyme = 1)
    F0=1.0, k_myo=0.5, rev_myo=0.30, d_myo=0.10,
    # immune (Mac = profibrotic SPP1+ pool, recruited by disease)
    k_mac=0.4, mac0=0.02, c_ab_mac=1.0, c_ecm_mac=0.3, d_mac=0.30,
    # signals
    bS_ab=0.3, bS_mac=0.1, bS_inj=0.8, c_ecm_s=0.03, d_S=1.3,
    bE_myo=1.0, d_E=0.5,
    # driver (control regime)
    I=0.10,
)
# the fibrotic driver level used for the IPF regime (single-parameter change)
I_IPF = 1.5


def rhs(t, y, p, coupled=True):
    AT2, T, AB, AT1, MyoF, Mac, S, ECM = np.maximum(y, 0.0)
    total_epi = AT2 + T + AB + AT1

    # --- signal (diffusible, fast) ---
    if coupled:
        S_prod = p["bS_ab"] * AB + p["bS_mac"] * Mac + p["bS_inj"] * p["I"] + p["c_ecm_s"] * ECM
    else:
        # no-coupling: signal comes only from injury; no AB/Mac/ECM feedback
        S_prod = p["bS_inj"] * p["I"]
    dS = S_prod - p["d_S"] * S

    # --- epithelial fate ---
    # injury (+ signal, if coupled) drives AT2 -> T
    drive = p["I"] + (p["c_s_inj"] * S if coupled else 0.0)
    trans = p["k_inj"] * drive * AT2
    dAT2 = (p["s_at2"] + p["p_at2"] * AT2 * (1.0 - total_epi / p["K_epi"])
            - trans - p["d_at2"] * AT2)
    r_eff = p["r0"] / (1.0 + p["c_res_s"] * S)        # resolution impaired by S
    a_eff = p["a0"] * S / (p["Ks"] + S)               # arrest driven by S
    dT = trans - (r_eff + a_eff + p["d_T"]) * T
    dAT1 = r_eff * T - p["d_AT1"] * AT1
    dAB = a_eff * T - p["d_AB"] * AB

    # --- mesenchyme: F0 conserved, MyoF activated by S ---
    if coupled:
        dMyoF = p["k_myo"] * S * (p["F0"] - MyoF) - (p["rev_myo"] + p["d_myo"]) * MyoF
    else:
        # no-coupling: myofibroblasts respond only to a fixed injury baseline, not S
        dMyoF = p["k_myo"] * (p["bS_inj"] * p["I"]) * (p["F0"] - MyoF) - (p["rev_myo"] + p["d_myo"]) * MyoF

    # --- immune: macrophage recruitment ---
    if coupled:
        rec = p["mac0"] + p["c_ab_mac"] * AB + p["c_ecm_mac"] * ECM
    else:
        rec = p["mac0"]
    dMac = p["k_mac"] * rec - p["d_mac"] * Mac

    # --- ECM ---
    dECM = p["bE_myo"] * MyoF - p["d_E"] * ECM

    return [dAT2, dT, dAB, dAT1, dMyoF, dMac, dS, dECM]


def steady_state(p, coupled=True, t_max=4000.0, y0=None):
    if y0 is None:
        y0 = [0.3, 0.02, 0.0, 0.05, 0.1, 0.2, 0.05, 0.1]
    sol = solve_ivp(rhs, (0, t_max), y0, args=(p, coupled), method="BDF",
                    rtol=1e-8, atol=1e-10, dense_output=False)
    y = np.maximum(sol.y[:, -1], 0.0)
    return dict(zip(STATE, y))


def composition(ss):
    """Within-lineage fractions comparable to the WP1 cell-state map."""
    epi = ss["AT2"] + ss["T"] + ss["AB"] + ss["AT1"]
    epi = epi if epi > 0 else 1.0
    return dict(
        AT2_frac=ss["AT2"] / epi,
        T_frac=ss["T"] / epi,
        AB_frac=ss["AB"] / epi,
        AT1_frac=ss["AT1"] / epi,
        MyoF_frac=ss["MyoF"],            # fraction of mesenchyme (F0=1)
        Mac=ss["Mac"], S=ss["S"], ECM=ss["ECM"],
    )


def with_params(**overrides):
    p = dict(DEFAULTS)
    p.update(overrides)
    return p
