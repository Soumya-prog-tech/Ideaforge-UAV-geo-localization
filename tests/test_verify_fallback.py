"""Matcher cascade (verify.fallback): the fallback runs only when the first matcher verifies nothing, its checks
become the result, and the config / gate group / experiment wiring (fake checks: no network, no GPU)."""

from pathlib import Path

import pandas as pd
import pytest

from geoloc.confidence.features import GROUPS
from geoloc.eval.benchmark import load_config
from geoloc.verify import verify as vf
from geoloc.verify.matchers import fallback_config, make_matcher
from geoloc.verify.verify import CandidateCheck

CFG = load_config("configs/default.yaml", dataset="thermal_uav")
PEAKS = [{"rank": k, "e": 100.0 * k, "n": 0.0, "score": 0.5, "rotation_deg": 0.0} for k in (1, 2, 3)]


class Fake:
    """A matcher whose check verifies the peaks of rank in `ok` (refined 1 m east, `inliers` inliers)."""

    def __init__(self, name, ok, inliers=50):
        self.name, self.ok, self.inliers, self.calls = name, set(ok), inliers, 0


def fake_check(image, row, cam, pmap, peak, matcher, vcfg, gsd, m, debug=False):
    matcher.calls += 1
    c = CandidateCheck(peak["rank"], peak["e"], peak["n"], peak["score"], 0.0)
    c.verified = c.plausible = peak["rank"] in matcher.ok
    c.e_ref, c.n_ref = peak["e"] + 1.0, peak["n"]
    c.n_inliers, c.time_s = (matcher.inliers if c.verified else 3), 0.25
    return c


def run(first, fallback=None):
    if fallback is not None:
        first.fallback, first.fallback_cfg = fallback, CFG["verify"]
    return vf.verify_candidates(None, pd.Series({"agl": 300.0}), {}, None, PEAKS, first, CFG["verify"])


@pytest.fixture(autouse=True)
def _fake(monkeypatch):
    monkeypatch.setattr(vf, "check_candidate", fake_check)


def test_no_fallback_configured_is_unchanged():
    res = run(Fake("lg", ok=[]))
    assert res.best is None and "v_fallback" not in res.signals and (res.e, res.n) == (100.0, 0.0)


def test_fallback_does_not_run_when_the_first_matcher_verifies():
    lg, lo = Fake("lg", ok=[2]), Fake("loftr", ok=[1])
    res = run(lg, lo)
    assert lo.calls == 0 and res.signals["v_fallback"] == 0.0
    assert res.checks[res.best].rank == 2 and (res.e, res.n) == (201.0, 0.0)


def test_fallback_result_replaces_the_first_when_nothing_verified():
    lg, lo = Fake("lg", ok=[]), Fake("loftr", ok=[3], inliers=40)
    res = run(lg, lo)
    top_k = min(len(PEAKS), int(CFG["verify"]["top_k"]))
    assert lg.calls == lo.calls == top_k and res.signals["v_fallback"] == 1.0
    assert res.checks[res.best].rank == 3 and (res.e, res.n) == (301.0, 0.0) and res.signals["v_inliers"] == 40
    assert res.signals["v_time_s"] == pytest.approx(0.25 * 2 * top_k)   # both passes


def test_neither_verifies_falls_back_to_the_coarse_top1():
    res = run(Fake("lg", ok=[]), Fake("loftr", ok=[]))
    assert res.best is None and res.signals["v_fallback"] == 1.0 and (res.e, res.n) == (100.0, 0.0)


def test_fallback_config_overrides_and_drops_nesting():
    v = {"matcher": "superpoint_lightglue", "top_k": 5, "polarity": "both", "second": {"matcher": "uasthn"},
         "fallback": {"matcher": "minima_loftr", "top_k": 3}}
    f = fallback_config(v)
    assert f == {"matcher": "minima_loftr", "top_k": 3, "polarity": "both"}
    assert fallback_config({"matcher": "sift"}) is None
    with pytest.raises(ValueError, match="fallback"):
        fallback_config({"matcher": "sift", "fallback": {"top_k": 3}})


def test_make_matcher_builds_the_fallback():
    m = make_matcher({**CFG["verify"], "matcher": "sift", "fallback": {"matcher": "sift", "top_k": 2}}, device="cpu")
    assert m.fallback.name == "sift" and m.fallback_cfg["top_k"] == 2 and not hasattr(m.fallback, "fallback")


