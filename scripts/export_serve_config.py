"""Write configs/serve/r3.yaml: the effective config of the shipped pipeline, as one data file (submission plan, stage S2).

    .venv/bin/python scripts/export_serve_config.py [--run outputs/benchmark/<R3 run>/ideaforge_dev] [--out configs/serve/r3.yaml]

Takes the run's own config.yaml (the merged defaults + profile + overrides of EXP-060+F4_fft_trt_nocroptta_att_R3, config hash
51186d627635), keeps the sections the online path reads, and applies the few serve-only changes (each is listed in the header
of the written file). No benchmark, dataset or path settings are kept. Weights / store / map paths are NOT in the file:
the caller (code/run) supplies them.
"""

import argparse
from pathlib import Path

import yaml

KEEP = ["seed", "prior", "scoring", "altitude_bands", "features", "coarse", "verify", "decide", "geometry", "fine", "map_prep"]
SERVE_CHANGES = {
    "coarse.search.region": "prior_disc (the benchmark R3 row searched whole_map on a 27.5 km2 map; a 100 km map needs the 5 km prior)",
    "verify.lightglue / verify.xoftr.weights": "dropped / supplied by the caller (not used by the xoftr matcher)",
    "coarse.cropTTA": "stays disabled",
    "confidence": "dropped: the gate is the saved model (geoloc.serve.gate), decide.group_by is null",
    "verify.engine": "trt_fp32: the three static parts of XoFTR as fp32 TensorRT engines built at start-up (fp16 = \"trt\" only after the pipeline-level check, loss < 0.3 points) (geoloc.serve.engine.prepare_matcher; per part PyTorch fallback)",
    "serve.per_candidate_s / xoftr_build_timeout_s": "soft-deadline default per verify candidate; time limit of one XoFTR engine build at start-up",
    "coarse.cfog": "added: CFOG rerank of the top-50 DINOv2 peaks on the gray map, cell/2, alpha 2.0 (EXP cfog_C2b; the choice is the same in all 10 region-group folds; geoloc.coarse.cfog_rerank)",
    "preprocess": "added: stretch_percentiles [2, 98] per scene (valid pixels), the setting of the pan-map experiments (geoloc.preprocess)",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="outputs/benchmark/EXP-060+F4_fft_trt_nocroptta_att_R3/ideaforge_dev")
    ap.add_argument("--dataset-profile", default="configs/datasets/ideaforge.yaml")
    ap.add_argument("--out", default="configs/serve/r3.yaml")
    a = ap.parse_args(argv)
    run = yaml.safe_load(open(Path(a.run) / "config.yaml"))
    ds = yaml.safe_load(open(a.dataset_profile))
    cfg = {k: run[k] for k in KEEP if k in run}
    cfg["uav_visloc"] = {"texture": run["uav_visloc"]["texture"]}
    cfg["coarse"]["search"]["region"] = "prior_disc"
    cfg["coarse"]["cropTTA"] = {**cfg["coarse"].get("cropTTA", {}), "enabled": False}
    cfg["verify"].pop("lightglue", None)
    cfg["verify"].setdefault("xoftr", {}).pop("weights", None)
    cfg["coarse"]["cfog"] = {"enabled": True, "mode": "rerank", "k": 50, "gsd_div": [2], "fuse_div": 2, "alpha": 2.0, "shift_cells": 1,
                             "rot_neighbours": 1, "n_orient": 9, "sigma_px": 0.8}
    cfg["verify"]["engine"] = "trt_fp32"
    cfg["verify"]["xoftr_trt"] = {}
    cfg["decide"] = {"min_expected_score": run["decide"]["min_expected_score"], "group_by": None}
    cfg["preprocess"] = {"stretch_percentiles": [2, 98]}
    cfg["serve"] = {"conventions": ds["conventions"], "stretch_percentiles": ds["images"]["stretch_percentiles"], "clahe": {"clip": 2.0, "tile": 8},
                  "per_candidate_s": 2.5, "xoftr_build_timeout_s": 300, "trt_build_timeout_s": 240}
    head = ("# Effective config of the shipped pipeline (scripts/export_serve_config.py). Source: the merged config of the R3 run\n"
            "# (EXP-060+F4_fft_trt_nocroptta_att_R3). Serve-only changes:\n"
            + "".join(f"#   {k}: {v}\n" for k, v in SERVE_CHANGES.items()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(head + yaml.safe_dump(cfg, sort_keys=True, default_flow_style=False))
    print(f"wrote {a.out}: sections {sorted(cfg)}")


if __name__ == "__main__":
    main()
