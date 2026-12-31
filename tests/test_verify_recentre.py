"""verify.recentre (nano_t8k, default off): with a verified best candidate, match once more with the tiles centred on its refined
position; the answer is the inlier-weighted mean of both when the second match verifies within max_shift_m (fake checks: no GPU)."""

import pandas as pd
import pytest

from geoloc.eval.benchmark import load_config
from geoloc.eval.overrides import apply_overrides
from geoloc.verify import budget
from geoloc.verify import verify as vf
from geoloc.verify.verify import CandidateCheck

CFG = load_config("configs/default.yaml", dataset="thermal_uav")
PEAKS = [{"rank": k, "e": 100.0 * k, "n": 0.0, "score": 0.5, "rotation_deg": 2.0 * k} for k in (1, 2, 3)]


class Fake:
    """Candidates of rank in `ok` verify (refined +1 m east, 60 inliers); a re-centred check (peak e not on the 100 m grid) verifies
    with `recheck` = (verified, inliers, extra east shift m)."""

    def __init__(self, ok, second=(True, 30, 3.0), clock=None):
        self.ok, self.recheck, self.calls, self.clock = set(ok), second, [], clock


def fake_check(image, row, cam, pmap, peak, matcher, vcfg, gsd, m, debug=False):
    matcher.calls.append(dict(peak))
    if matcher.clock is not None:
        matcher.clock[0] += 0.6                              # each check takes 0.6 s on the budget's clock
    c = CandidateCheck(peak["rank"], peak["e"], peak["n"], peak["score"], peak["rotation_deg"])
    if peak["e"] % 100.0:                                    # the re-centred check
        ok, inl, dx = matcher.recheck
        c.verified = c.plausible = ok
        c.e_ref, c.n_ref, c.n_inliers = peak["e"] + dx, peak["n"], inl
    else:
        c.verified = c.plausible = peak["rank"] in matcher.ok
        c.e_ref, c.n_ref = peak["e"] + 1.0, peak["n"]
        c.n_inliers = 60 if c.verified else 3
        c.polarity = "inverted" if peak["rank"] == 2 else "normal"
    c.time_s = 0.25
    return c


@pytest.fixture(autouse=True)
def _fake(monkeypatch):
    monkeypatch.setattr(vf, "check_candidate", fake_check)


def run(m, recentre=None, limit=None):
    vcfg = {**CFG["verify"], "top_k": 3}
    if recentre is not None:
        vcfg["recentre"] = recentre
    return vf.verify_candidates(None, pd.Series({"agl": 300.0}), {}, None, PEAKS, m, vcfg, limit=limit)


def test_off_by_default():
    m = Fake(ok=[2])
    res = run(m)
    assert len(m.calls) == 3 and (res.e, res.n) == (201.0, 0.0) and "v_recentre" not in res.signals


def test_recentre_averages_by_inliers():
    m = Fake(ok=[2], second=(True, 30, 3.0))
    res = run(m, {"max_shift_m": 10.0})
    pk = m.calls[-1]
    assert len(m.calls) == 4
    assert (pk["rank"], pk["e"], pk["n"], pk["rotation_deg"], pk["polarity"]) == (2, 201.0, 0.0, 4.0, 1)   # centred on the refined answer
    assert res.e == pytest.approx((60 * 201.0 + 30 * 204.0) / 90) and res.n == 0.0
    assert res.signals["v_recentre"] == 1.0 and res.signals["v_recentre_shift_m"] == pytest.approx(3.0)
    assert res.checks[res.best].e_ref == 201.0                                                             # the checks are unchanged


@pytest.mark.parametrize("second", [(True, 30, 12.0), (False, 5, 1.0)])
def test_recentre_kept_only_when_verified_within_max_shift(second):
    m = Fake(ok=[2], second=second)
    res = run(m, {"max_shift_m": 10.0})
    assert len(m.calls) == 4 and (res.e, res.n) == (201.0, 0.0) and res.signals["v_recentre"] == 0.0


def test_no_recentre_without_a_verified_candidate():
    m = Fake(ok=[])
    res = run(m, {"max_shift_m": 10.0})
    assert len(m.calls) == 3 and (res.e, res.n) == (100.0, 0.0) and "v_recentre" not in res.signals


def test_no_recentre_when_the_budget_has_no_time_left():
    t = [0.0]
    lim = budget.Budget(deadline=1.0, per_candidate_s=2.5, clock=lambda: t[0])
    m = Fake(ok=[1], clock=t)
    res = run(m, {"max_shift_m": 10.0}, limit=lim)          # after the first candidate 0.6 + 0.6 > 1: no second one, no re-centring
    assert len(m.calls) == 1 and (res.e, res.n) == (101.0, 0.0) and "v_recentre" not in res.signals


def test_overrides_accept_the_t8k_verify_keys():
    cfg, applied = apply_overrides(CFG, ["verify.recentre={max_shift_m: 10}", "verify.high_alt={above_m: 600, gsd_mode: adaptive}",
                                         "verify.very_high_alt={above_m: 2000, max_upsample: 0.7}"])
    assert cfg["verify"]["recentre"] == {"max_shift_m": 10}
    assert cfg["verify"]["high_alt"] == {"above_m": 600, "gsd_mode": "adaptive"}
    assert cfg["verify"]["very_high_alt"] == {"above_m": 2000, "max_upsample": 0.7}
