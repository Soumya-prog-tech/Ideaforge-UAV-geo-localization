"""coarse.high_alt_nms without the re-rank (experiments/abl_none): only the NMS radius applies; with it, radius and pool as before."""
from geoloc.coarse.search import high_alt_nms

H = {"above_m": 1200, "radius_frac": 0.1, "k": 200}


def ccfg(rerank_on):
    return {"nms": {"radius_frac": 0.5, "top_k": 40}, "cfog": {"enabled": rerank_on, "k": 50}, "high_alt_nms": H}


def test_with_rerank_unchanged():
    c = high_alt_nms(ccfg(True), 1500.0)
    assert (c["nms"]["radius_frac"], c["cfog"]["k"], c["nms"]["top_k"]) == (0.1, 200, 40)


def test_without_rerank_only_the_radius():
    c = high_alt_nms(ccfg(False), 1500.0)
    assert (c["nms"]["radius_frac"], c["cfog"]["k"], c["cfog"]["enabled"]) == (0.1, 50, False)


def test_below_the_altitude_nothing_changes():
    for on in (True, False):
        assert high_alt_nms(ccfg(on), 500.0) == ccfg(on)
