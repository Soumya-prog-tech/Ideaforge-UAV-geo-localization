"""The render-match rename (docs/RENAMES.md): no tracked file carries an old name, the pattern catches every old form and
spares the look-alikes, old run tables load under the new names, and the V7 answer gate decides the same on an old run."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.sharing import old_names as ON
from geoloc.eval import renamed_columns as RC

REPO = Path(__file__).resolve().parents[1]


def test_no_tracked_file_carries_an_old_name():
    hits = ON.hits(REPO)
    assert not hits, "old names (docs/RENAMES.md):\n" + "\n".join(hits[:50])


def test_the_pattern_catches_every_old_form_and_spares_look_alikes():
    old = ["verify." + "photo" + "_view", "Photo" + "View", "photo" + " view", "PHOTO" + "-VIEW", "v_p" + "v_ran", "p" + "v_mode",
           "check_candidate_" + "pv", "pprime_no" + "p" + "v_high", "pprime_p" + "vgsd_high", "f985_p" + "vbest", "pprime/p" + "v-best",
           "f\"p" + "v_{k}\""]
    for s in old:
        assert ON.OLD.search(s), s
    for s in ["spv_b_ids", "spvs_fine", "data['spv_w_pt0_i']", "pv = prior_view(img)", "pv.sum()", "pval", "r.pvalue", "render_match",
              "the photo's view", "rmatch"]:
        assert not ON.OLD.search(s), s


def test_exempt_files_exist_and_are_only_the_mapping_files():
    assert set(ON.EXEMPT) == {"docs/RENAMES.md", "geoloc/eval/renamed_columns.py", "bench/sharing/old_names.py"}
    assert all((REPO / f).is_file() for f in ON.EXEMPT)


def test_old_run_tables_load_under_the_new_names():
    old = {a: [1.0, 0.0] for a in RC.RENAMED}
    df = pd.DataFrame({**old, "sig_v_inliers": [10, 20]})
    up = RC.upgrade(df)
    assert set(RC.RENAMED.values()) <= set(up.columns) and not set(RC.RENAMED) & set(up.columns)
    assert list(df.columns) == [*old, "sig_v_inliers"]                       # the input is not changed
    both = pd.DataFrame({"sig_v_render_match": [5.0], next(k for k, v in RC.RENAMED.items() if v == "sig_v_render_match"): [9.0]})
    assert RC.upgrade(both)["sig_v_render_match"].tolist() == [5.0]          # a column under its new name is never overwritten


RUN_37A0EB = "20261129-1625-soumya_jhunjhunwala-pprime_clean_w1x-37a0eb"
GATES = {"timing-free V7": "/media/soumya/Windows-SSD/geoloc/gate_va/hw1x_notime/gates/gate_v7.joblib",
         "50-feature V7": "/media/soumya/Windows-SSD/geoloc/gate_va/hw1x/gates/gate_v7.joblib"}


@pytest.mark.parametrize("gate", list(GATES))
def test_v7_decisions_on_37a0eb_are_unchanged_by_the_rename(gate):
    """37a0eb was written under the old names. V7 reads none of them: the same decisions (and score) from the table as written and
    as loaded under the new names; the known replay 4537 points / 489 answered / 0 wrong (n = 500)."""
    import joblib

    from bench.sharing.hub import OUT_ROOT
    from geoloc.confidence import va_gate as V
    from geoloc.eval.score import band_index, band_point_values
    run, g = OUT_ROOT / RUN_37A0EB, Path(GATES[gate])
    if not (run / "per_image.parquet").is_file() or not g.is_file():
        pytest.skip("run 37a0eb or the V7 file is not on this machine")
    import yaml
    df = pd.read_parquet(run / "per_image.parquet")
    assert set(RC.RENAMED) & set(df.columns), "37a0eb should carry the old column names"
    d = joblib.load(g)
    assert not [c for c in d["model"].cols if ON.OLD.search(c) or "render_match" in c], "V7 reads a renamed column"
    sc = yaml.safe_load((run / "config.yaml").read_text())["scoring"]
    band = band_index(pd.to_numeric(df["err_sigma"], errors="coerce").to_numpy(float), sc)
    pts = band_point_values(sc)[band]
    dec = {}
    for k, t in {"as written": df, "new names": RC.upgrade(df)}.items():
        dec[k] = V.decide(d["model"].score(V.build_X(t, d["features"])), t)
    assert np.array_equal(dec["as written"], dec["new names"])
    a = dec["new names"]
    assert (len(df), int(pts[a].sum()), int(a.sum()), int((a & (band == 4)).sum())) == (500, 4537, 489, 0)
