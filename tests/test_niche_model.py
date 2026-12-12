"""Lock the WP4 coupled niche model's qualitative behavior (gate G4 claims)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hdt_phase1.niche_model import with_params, steady_state, composition, I_IPF, DEFAULTS


def test_control_is_healthy():
    c = composition(steady_state(with_params(I=DEFAULTS["I"])))
    assert c["AB_frac"] < 0.05, "aberrant basaloid should be ~absent in control"
    assert c["AT2_frac"] > 0.2, "AT2 should be abundant in control"


def test_ipf_reproduces_wp1_directions():
    ctl = composition(steady_state(with_params(I=DEFAULTS["I"])))
    ipf = composition(steady_state(with_params(I=I_IPF)))
    assert ipf["AT2_frac"] < ctl["AT2_frac"]      # AT2 down
    assert ipf["AB_frac"] > ctl["AB_frac"]        # aberrant up
    assert ipf["AT1_frac"] < ctl["AT1_frac"]      # AT1 down
    assert ipf["MyoF_frac"] > ctl["MyoF_frac"]    # myofibroblast up


def test_block_ab_signal_reduces_fibrosis():
    """P6 held-out: blocking the aberrant-basaloid signal hub lowers ECM."""
    base = composition(steady_state(with_params(I=I_IPF)))
    p = with_params(I=I_IPF); p["bS_ab"] = 0.0
    blocked = composition(steady_state(p))
    assert blocked["ECM"] <= base["ECM"]
