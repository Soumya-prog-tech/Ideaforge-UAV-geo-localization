#!/usr/bin/env python
"""Diagnose the refiner's worst moves on real frames: overlays and the cost at the truth.

    PYTHONPATH=. python scripts/analysis/refiner_diagnose.py --run <bench run folder> \
        [--ckpt /media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/best.pt] [--band 600 2000] [--n 8] \
        [--out /media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/diagnose_<run id>]

Frames: the n refined frames (start final, refine_real_<ckpt>/scored.parquet of scripts/analysis/refine_real_eval.py) in the band whose
error / sigma grew most from the chain to the refined position. Each frame is refined again exactly as that script did (same frame, patch,
anchors, grid), and saved as <frame>.png (2 x 4 panels):
  photo (the refiner's input) | map at the chain pose | map at the refined pose | map at the truth (truth position, chain rotation / height)
  photo confidence (level 0) | map confidence (start view) | checkerboard photo / map at chain | checkerboard photo / map at refined
Numbers (summary.csv, report.md): errors (sigma), move, heading and height change, patch GSD / native GSD, mean confidence, visible
anchors, and the refiner's level-0 cost at the start (chain), refined and truth poses (truth: the lower of the chain and the refined
rotation / height at the true position). Reading:
  cost(truth) < cost(refined): the objective prefers the truth; the solver ended in another basin (wrong-basin convergence)
  cost(truth) >= cost(refined): the features prefer the wrong place: scale (height change / GSD ratio) or texture / contrast (domain gap)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "analysis"))

import refine_real_eval as X  # noqa: E402

from geoloc.eval.renamed_columns import (
    upgrade,  # old runs' column names (docs/RENAMES.md)
)
from geoloc.refine import stage as RS  # noqa: E402


def pick(scored: pd.DataFrame, lo: float, hi: float, n: int) -> pd.DataFrame:
    """The n refined frames in [lo, hi) m with the largest growth of error / sigma (chain -> refined from the final start)."""
    s = scored[(scored.alt >= lo) & (scored.alt < hi) & (scored.status_final == "refined")].copy()
    s["d_sigma"] = s.err_sigma_ref_final - s.err_sigma_chain
    return s.sort_values("d_sigma", ascending=False).head(n)


def costs(model, scfg, amp, device, fr, K_new, pt, sp, sigma, n_anchors, erode, poses: dict) -> dict:
    """Level-0 cost and visible fraction of each pose {name: (R_cw, C patch metres)} on the start view's anchors (refine_frame's terms)."""
    import torch

    from geoloc.refine import lm
    from geoloc.refine import train as T
    from geoloc.refine.prior_view import lift_anchors, prior_view
    h, w = fr.shape
    gsd, S = pt["gsd"], pt["img"].shape[0]
    C0 = np.array([sp["e"] - pt["centre"][0], sp["n"] - pt["centre"][1], sp["h"]])
    pv = prior_view(pt["img"], pt["valid"], gsd, sp["R_cw"], C0, K_new, w, h, 0.0)
    anchors, apx, aok = lift_anchors(np.random.default_rng(0), pv, gsd, S, n_anchors, erode, 0.0)
    ref = np.where(pv["valid"], pv["ref"], 0.0).astype(np.float32)
    t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)[None]       # noqa: E731
    out = {}
    with torch.no_grad():
        b = {"thermal": t(fr)[:, None], "ref": t(ref)[:, None], "anchors_px": t(apx)}
        lv_q, ref_t = T.features(model, b, amp)
        anchors_t, ok_t, K_t = t(anchors), torch.as_tensor(aok, device=device)[None], t(K_new)
        for name, (R_cw, C) in poses.items():
            R0, t0 = lm.world_to_camera(t(R_cw), t(C))
            with torch.autocast(device_type=R0.device.type, enabled=False):
                lv, rf, an, Kc, Rc, tc, _ = lm._cast(lv_q, ref_t, anchors_t, K_t, R0[:, None], t0[:, None], model.damping)
                c, vis = lm.total_cost(lv, rf, 0, an, ok_t, Kc, Rc, tc, scfg, None)
            out[name] = (float(c[0, 0]), float(vis[0, 0]))
    return out


def checker(a, b, k: int = 8) -> np.ndarray:
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((yy * k // h) + (xx * k // w)) % 2 == 0
    return np.where(m, a, b)


def render(pt, R_cw, C, K_new, w, h) -> np.ndarray:
    from geoloc.refine.prior_view import prior_view
    pv = prior_view(pt["img"], pt["valid"], pt["gsd"], R_cw, C, K_new, w, h, 0.0)
    if pv is None:
        return np.zeros((h, w), np.float32)
    return np.where(pv["valid"], pv["ref"], 0.0).astype(np.float32)


def figure(path: Path, title: str, panels: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(20, 8.6))
    for ax, (img, name, cmap) in zip(axs.ravel(), panels):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1 if cmap == "gray" else None)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def md_table(d: pd.DataFrame) -> str:
    """A markdown table (no tabulate in the venv): floats with 3 decimals."""
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)                       # noqa: E731
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
                     + ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path, default=Path("/media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/best.pt"))
    ap.add_argument("--dataset", type=Path, default=REPO / "configs" / "datasets" / "ideaforge_high_ncf_g2.yaml")
    ap.add_argument("--data-root", type=Path, default=X.DEFAULT_DATA_ROOT)
    ap.add_argument("--band", type=float, nargs=2, default=(600.0, 2000.0))
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    from geoloc.geometry.crs import latlon_to_utm
    rr = a.run / f"refine_real_{a.ckpt.parent.name}_{a.ckpt.stem}"
    scored = pd.read_parquet(rr / "scored.parquet")
    sel = pick(scored, *a.band, a.n)
    out = a.out or a.ckpt.parent / f"diagnose_{a.run.name.rsplit('-', 1)[-1]}"
    out.mkdir(parents=True, exist_ok=True)
    pi = upgrade(pd.read_parquet(a.run / "per_image.parquet")).set_index("filename")
    inp = X.Inputs(a.run, a.dataset, a.data_root)
    model, cfg, scfg, n_anchors, erode, epoch = RS.load_model(a.ckpt, a.device)
    amp = bool(cfg["train"].get("amp", True)) and a.device.startswith("cuda")
    rows = []
    for fn, srow in sel.iterrows():
        r = pi.loc[fn].copy()
        r["filename"] = fn
        sigma, agl = float(r.sigma_m), float(r.alt)
        fr, K, dist, K_new = inp.frame(fn)
        h, w = fr.shape
        sp = X.start_pose(r, agl, "final")
        pt = inp.patch(sp["R_cw"], sp["e"], sp["n"], sp["h"], sigma, K, dist, K_new, w, h)
        res = RS.refine_frame(model, scfg, amp, a.device, fr, K_new, pt, sp, sigma, n_anchors, erode, keep_maps=True)
        if res["status"] != "ok":
            print(f"{fn}: {res['status']} on the re-run; skipped", flush=True)
            continue
        te, tn, _ = latlon_to_utm(np.array([r.lat_true]), np.array([r.lon_true]), epsg=inp.map.epsg)
        ce, cn = pt["centre"]
        C0, C1, R1 = res["C0"], res["C1"], res["R1_cw"]
        Ct0 = np.array([te[0] - ce, tn[0] - cn, sp["h"]])
        Ct1 = np.array([te[0] - ce, tn[0] - cn, C1[2]])
        c = costs(model, scfg, amp, a.device, fr, K_new, pt, sp, sigma, n_anchors, erode,
                  {"start": (sp["R_cw"], C0), "refined": (R1, C1), "truth_chain_rot": (sp["R_cw"], Ct0), "truth_ref_rot": (R1, Ct1)})
        truth_key = min(("truth_chain_rot", "truth_ref_rot"), key=lambda k: c[k][0])
        native = agl / float(K_new[0, 0])
        mp = res["maps"]
        m_chain, m_ref = render(pt, sp["R_cw"], C0, K_new, w, h), render(pt, R1, C1, K_new, w, h)
        m_truth = render(pt, sp["R_cw"] if truth_key == "truth_chain_rot" else R1, Ct0 if truth_key == "truth_chain_rot" else Ct1, K_new, w, h)
        rec = {"filename": fn, "alt": agl, "view": "render_match" if r.get("sig_v_render_match") == 1 else "canvas", "sigma_m": sigma,
               "err_sigma_chain": srow.err_sigma_chain, "err_sigma_ref": srow.err_sigma_ref_final,
               "move_m": float(np.hypot(*(C1[:2] - C0[:2]))), "move_sigma": float(np.hypot(*(C1[:2] - C0[:2])) / sigma),
               "dheading_deg": float((X.heading_deg(R1) - X.heading_deg(sp["R_cw"]) + 180) % 360 - 180),
               "dh_pct": float(100 * (C1[2] - C0[2]) / C0[2]), "patch_gsd_m": pt["gsd"], "native_gsd_m": native,
               "gsd_ratio": pt["gsd"] / native, "conf_photo_mean": float(mp["conf_photo"].mean()),
               "conf_ref_mean": float(mp["conf_ref"][res["ref_valid"]].mean()) if res["ref_valid"].any() else np.nan,
               "anchors_ok": int(res["n_anchors_ok"]), "vis_start": c["start"][1], "vis_ref": c["refined"][1],
               "cost_start": c["start"][0], "cost_refined": c["refined"][0], "cost_truth": c[truth_key][0], "truth_rot": truth_key[6:],
               "solver_cost_start": res["cost_start"], "solver_cost_ref": res["cost_ref"]}
        rec["verdict"] = "wrong basin (cost truth < refined)" if rec["cost_truth"] < rec["cost_refined"] else "objective prefers the wrong place"
        rows.append(rec)
        title = (f"{fn}  {agl:.0f} m ({rec['view']} view)  chain {rec['err_sigma_chain']:.2f}σ -> refined {rec['err_sigma_ref']:.2f}σ  move "
                 f"{rec['move_m']:.1f} m  dψ {rec['dheading_deg']:+.1f}°  dh {rec['dh_pct']:+.1f} %  GSD patch/native {rec['gsd_ratio']:.2f}\n"
                 f"cost start {rec['cost_start']:.4f}  refined {rec['cost_refined']:.4f}  truth {rec['cost_truth']:.4f} ({rec['truth_rot']} rotation)"
                 f"  -> {rec['verdict']}")
        figure(out / f"{Path(fn).stem}.png", title, [
            (fr, "photo (refiner input)", "gray"), (m_chain, "map at chain pose", "gray"), (m_ref, "map at refined pose", "gray"),
            (m_truth, "map at truth", "gray"), (mp["conf_photo"], "photo confidence (level 0)", "viridis"),
            (np.where(res["ref_valid"], mp["conf_ref"], np.nan), "map confidence (start view)", "viridis"),
            (checker(fr, m_chain), "checker photo / map at chain", "gray"), (checker(fr, m_ref), "checker photo / map at refined", "gray")])
        print(f"{fn}: {rec['verdict']}; cost start {rec['cost_start']:.4f} refined {rec['cost_refined']:.4f} truth {rec['cost_truth']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    cols = ["filename", "alt", "view", "err_sigma_chain", "err_sigma_ref", "move_m", "dheading_deg", "dh_pct", "gsd_ratio", "conf_photo_mean",
            "conf_ref_mean", "vis_start", "vis_ref", "cost_start", "cost_refined", "cost_truth", "verdict"]
    md = (f"# Refiner diagnosis ({a.ckpt.parent.name}/{a.ckpt.name}, epoch {epoch}) on {a.run.name}: {len(df)} worst-moved refined frames, "
          f"{a.band[0]:.0f}-{a.band[1]:.0f} m\n\n" + md_table(df[cols]) + "\n")
    (out / "report.md").write_text(md)
    print(md)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
