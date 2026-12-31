"""coarse.rerank.cfog_score (rudra_v3): CFOG's score alone can differ from the shared coarse.rerank.score; absent = unchanged."""
import numpy as np
import pytest

from geoloc.coarse import cfog_rerank as C

BASE = {"cfog": {"enabled": True, "alpha": 0.5}, "rerank": {"descriptor": "cfog+mind"}}


def ccfg(**rerank):
    return {**BASE, "rerank": {**BASE["rerank"], **rerank}}


def test_default_follows_the_shared_score():
    assert C.settings(ccfg())["cfog_score"] == "cos"
    assert C.settings(ccfg(score="zncc"))["cfog_score"] == "zncc"
    s = C.settings(ccfg(cfog_score="zncc"))
    assert (s["cfog_score"], s["score"]) == ("zncc", "cos")


def test_unknown_value_is_refused():
    with pytest.raises(ValueError):
        C.settings(ccfg(cfog_score="ncc"))


@pytest.mark.parametrize("rerank, want", [({}, {"cfog": "cos", "mind": "cos"}), ({"cfog_score": "zncc"}, {"cfog": "zncc", "mind": "cos"}),
                                          ({"score": "zncc"}, {"cfog": "zncc", "mind": "zncc"})])
def test_each_descriptor_gets_its_score(monkeypatch, rerank, want):
    used = {}
    current = []
    monkeypatch.setattr(C, "batch_descriptors", lambda desc, *a, **k: (current.append(desc), (None, None))[1])
    monkeypatch.setattr(C, "query_inputs", lambda *a, **k: (None, None))
    monkeypatch.setattr(C, "rotation_set", lambda *a, **k: [0])
    monkeypatch.setattr(C, "pool_best_scores", lambda Wd, Wo, Qd, Qo, uses, device=None, score="cos": used.__setitem__(current[-1], score) or np.zeros(len(uses)))
    s = C.settings(ccfg(**rerank))
    for desc in ("cfog", "mind"):
        C.descriptor_scores(desc, (None, None), [{"rotation_deg": 0.0}], None, s, s["fuse_div"])
    assert used == want
