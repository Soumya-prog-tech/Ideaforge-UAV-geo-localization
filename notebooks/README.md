# Notebooks

Exploration and figures. Notebooks look at data and results; the logic lives in `geoloc`.

## Rules

1. **Notebooks only import `geoloc` and call functions.** No pipeline logic in a cell.
2. **Any helper longer than a few lines goes into the package** (plots: `geoloc/viz/`), with a
   unit test, so scripts and other notebooks can reuse it.
3. **Parameters come from configs** (`configs/*.yaml`, `configs/datasets/*.yaml`). A notebook
   may pick which subset to look at, but never redefines a rule or threshold.
4. **Every notebook starts with** `%load_ext autoreload` / `%autoreload 2`, then a cell that
   finds the repo root, loads the config and resolves every path from the root, so it runs the
   same from any working directory:

   ```python
   %load_ext autoreload
   %autoreload 2
   ```
   ```python
   from pathlib import Path
   import yaml
   ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
   CFG = yaml.safe_load(open(ROOT / "configs/datasets/thermal_uav.yaml"))
   P = {k: ROOT / v for k, v in CFG["paths"].items()}
   ```
5. **Outputs are never committed.** The `nbstripout` git filter strips them on `git add`
   (setup: README.md, "Notebooks"), together with `metadata.kernelspec` and
   `metadata.language_info`, which editors rewrite just by opening a notebook. That part needs a
   once-per-clone setting (nbstripout 0.9 has no repo-level config file):
   `git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info"`.
   Build stamps (`build_commit`, manifest `code_version`) ignore notebooks anyway
   (`geoloc.provenance`). Figures worth keeping are saved to `outputs/notebooks/<NN>/`
   (gitignored) or regenerated.
   One git quirk remains: when an editor changes a notebook's size (e.g. a longer kernel name),
   `git status` lists it as modified even though `git diff` is empty (git skips the filter when
   the size differs). `git add notebooks/` clears it and stages nothing.
6. **Name notebooks `NN_topic.ipynb`** and keep them runnable top to bottom:
   `uv run --group nb jupyter nbconvert --execute --to notebook --inplace notebooks/<NN>_*.ipynb`.

## Kaggle / Colab notebooks (`kaggle/`)

Self-contained notebooks for a cloud GPU, where the repo isn't installed. They are the one
exception to rules 1–3: they copy the `geoloc` logic they need and say in their first cell what
they copy and where it differs.

| notebook | what it shows |
|---|---|
| `kaggle/trt_superpoint_lightglue.ipynb` | SuperPoint + LightGlue (verify step), stock and MINIMA weights, in PyTorch vs TensorRT FP16 on Thermal-UAV: parity (keypoints, matches, verify decisions), latency per stage and per frame (10 tiles), peak memory, accuracy on the right tile vs decoys; a CLAHE query variant; a decision-rule lab that re-scores the matches with the PS points (+10/+6/+3/0/−20 by error in σ) and compares inlier thresholds and homography vs similarity fits with a cross-validated gain (runs without a GPU from the saved `lab_inputs.pkl`); exports the ONNX files for a Jetson rebuild |

## Notebooks

| notebook | what it shows |
|---|---|
| `00_thermal_uav_data.ipynb` | Thermal-UAV meta table: counts, flight tracks on the map (split / area / test vs dev), AGL from DSM vs laser, heading per flight, a frame gallery |
| `02_orientation_check.ipynb` | Thermal-UAV orientation check at the true pose: 8 heading/flip variants x 2 scores, win rates by day/night and city/village, rot0 shifts, visual checks, DSM vs laser AGL, fine heading sweep |
| `03_thermal_sets_and_priors.ipynb` | Thermal-UAV benchmark sets and simulated priors: flights and black-wedge mask on the map, thermal_smoke / thermal_quick (counts, photos), one prior step by step (disc clipped to the valid map, footprint to scale), prior distance and search-area statistics, the per-name seeding check |
| `04_coarse_search_explained.ipynb` | Coarse search of chosen frames of a benchmark run, replayed with the run's config: query canvas and rotations, query vs map cells at the truth (PCA RGB, cosine), heat map with peaks and NMS, score distribution and truth rank (z, frac_above, distinct_above), top-5 gallery, score vs rotation, prior_disc vs whole_map, a day/night pair |
| `05_failure_diagnosis.ipynb` | Why zero-shot thermal coarse search fails: query collapse onto a common thermal direction and where it lives on the map, decoy texture / no-data / water statistics vs truth vs random, heat-map stripes from the tiled map encoding, a gallery of wrong top-1 answers (inputs: `scripts/diagnose_{offset,decoys,stripes}.py`) |
