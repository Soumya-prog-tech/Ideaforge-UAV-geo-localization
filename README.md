# geoloc — UAV visual geo-localisation

Inter IIT Tech Meet 15.0, ideaForge problem statement. Given a **thermal (IR)** UAV image with
a location prior within 5 km plus altitude, attitude and camera metadata, find its position on a
~100 × 100 km satellite map, or answer "no match". The final system runs on a Jetson Orin. The
code locates the image-centre ground point; the competition asks for the drone's GNSS position
(the two differ by < 1 m for nadir frames). Thermal-UAV is the primary dataset; UAV-VisLoc (EO)
is kept as a legacy dataset.

The design is in [docs/pipeline.md](docs/pipeline.md).

**Naming (2026-11-29): the coarse query transform, formerly written "W", is called Tungsten.** Docs and comments use that name; file names, model ids and code
identifiers keep their old spelling so nothing breaks (`query_transform/all.npz` holding the arrays `W` and `b`, `nce_coral_384_fused`, `w8B`, `latest_W_clean`).

## Latest build: rudra_v4 (2026-12-02, not the final configuration)

[experiments/rudra_v4.yaml](experiments/rudra_v4.yaml) = `rudra_v3` with CFOG and MIND weights 1.0 / 1.0, zero-mean NCC for both re-rank scores
and the GLO-30 DEM heights in the PnP solves only (`geometry.dem_scope: pnp`). On the 378 Pokhran dev frames (laptop, no per-frame deadline,
stand-in V7 gate): 93.54, 0 wrong, against 90.85 for `rudra_v3` (+2.70 [+1.48, +4.02]). The DEM gives most of it (+2.28 against the same
setup without it); the weights and NCC / cosine choices are within noise. The DEM needs the frame's `alt_takeoff_pt_dem` (or
`geometry.takeoff_height_m`) and the GLO-30 tiles of the map area. Label: fitted on evaluation frames. The runs and a per-altitude breakdown
are in [docs/analysis/rerank_ablation_rudra_v3.md](docs/analysis/rerank_ablation_rudra_v3.md). The previous build, `rudra_v3`
([experiments/rudra_v3.yaml](experiments/rudra_v3.yaml)), scored 90.85 in the same setup.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --inexact                       # create .venv: Python 3.10, the team image's stack (torch 2.8 cu126, scikit-learn 1.7.2, TensorRT 10.3)
bash scripts/setup_venv.sh --fix-execstack   # Debian 13 / glibc >= 2.41 only: lets TensorRT 10.3 load (once per fresh install)
uv run pytest                           # run tests
```

Datasets go under `data/` (gitignored), download the UAV_VisLoc from https://github.com/IntelliSensing/UAV-VisLoc

### Notebooks

```bash
uv sync --group nb                                         # jupyterlab, ipykernel, matplotlib, nbstripout
uv run --group nb nbstripout --install --attributes .gitattributes   # once per clone
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info"   # once per clone
uv run --group nb jupyter lab notebooks/
```

`nbstripout` is a git filter: notebook outputs are stripped when a notebook is staged, so they
are never committed (`.gitattributes` is in the repo; the filter itself lives in each clone's
`.git/config`, hence the once-per-clone install). The extra keys also strip the kernel choice
and Python version that editors write into a notebook when it is opened (VS Code: "geoloc
(3.10.x)"), so opening a notebook does not leave a diff. Committed notebooks therefore have no
kernelspec: Jupyter / VS Code ask for a kernel once (pick the project's `.venv`), and `jupyter
nbconvert --execute` uses the default `python3` kernel of the environment it runs in. Rules for notebooks: [notebooks/README.md](notebooks/README.md).

## Run end to end (the competition entry point)

```bash
uv run python -m geoloc.cli <reference_data_folder> <input_folder> <output_path>
```

- `reference_data_folder`: satellite GeoTIFF(s) of the region. The map is prepared and encoded
  on the first run and cached under `outputs/cli/<folder name>/` (`--work-dir`).
- `input_folder`: `queries.csv` + `images/` (interim format, [geoloc/io/queries.py](geoloc/io/queries.py);
  `scripts/export_queries.py` builds one from UAV-VisLoc).
- `output_path`: `name, status, latitude, longitude, confidence`, plus
  `<output_path>.decisions.csv` with every image's decision, reason, signals and timings.
- Confidence model: `confidence.model_path` in the config or `--confidence-model`. Without
  one, the fallback rule answers exactly the verified images.
- **Open item:** the CLI is still the UAV-VisLoc-era entry point (cameras from
  `uav_visloc.cameras`, interim formats). The organisers' thermal input/output format is not
  published; adapting the CLI is a later step.

```bash
uv run python scripts/export_queries.py --site 06 --every 10 --out outputs/cli_inputs/06_every10
uv run python -m geoloc.cli data/UAV_VisLoc/06 outputs/cli_inputs/06_every10 outputs/cli/06_every10.csv
uv run python scripts/evaluate.py --pred outputs/cli/06_every10.csv --split dev --names-from-pred
```

## Benchmarking

The shipped serve path is measured with `bench/`: it starts `geoloc.serve.server` once, runs a frame set through the serve loop exactly as the
competition does, scores the answers with the official sigma rule and writes one results row (52 columns) to `results/runs/<run_id>.csv`
(full outputs in `outputs/runs/<run_id>/`). How it works, the experiment and dataset files and every column: [docs/BENCHMARK.md](docs/BENCHMARK.md).
The reasons behind the shipped configuration: [docs/design/serve_choices.md](docs/design/serve_choices.md).

```bash
uv run bench run experiments/final.yaml --frames dev --smoke     # 20 frames
uv run bench run experiments/final.yaml --frames all             # all 500 ideaforge d1 frames
uv run bench table                                               # every committed row, best first
uv run bench ui [REF] [--frame NAME] [--vs REF2]                 # the results app: leaderboard, a run, a frame, or a comparison
```
Commands: `run`, `config`, `sync`, `table`, `ui`. Code: `bench/core/` (run and list runs), `bench/metrics/` (scoring, the row), `bench/analysis/` (the
maths behind the app's pages), `bench/sharing/` (Hugging Face, the CI check), `bench/ui/` (the app). One line per module: docs/BENCHMARK.md section 11.

The old benchmark (`scripts/benchmark.py`, `benchmarks/`, `EXP-nnn` experiments) was removed; it is in git history under the tag `pre-bench-refactor`.

## Pipeline: what is implemented and where

Design: [docs/pipeline.md](docs/pipeline.md). Per-folder details: [geoloc/README.md](geoloc/README.md).

| Step | What it does | Implemented in | Run with | Status |
|---|---|---|---|---|
| Data | UAV-VisLoc CSVs → clean metadata table (AGL from the DEM, drop/flag rules, texture tags) | `geoloc/io/uav_visloc.py`, `geoloc/io/dem.py` | `scripts/build_uav_visloc_meta.py` | built |
| Datasets | Thermal-UAV (primary) and UAV-VisLoc (legacy) as benchmark profiles: meta table, priors, cameras, sets, map | `geoloc/io/thermal_uav.py`, `geoloc/eval/datasets.py`, `configs/datasets/thermal_uav.yaml` | `python -m geoloc.io.thermal_uav build` | built |
| Priors | Simulated 5 km prior per image (uniform in area; Thermal-UAV seeded per frame name) | `geoloc/eval/priors.py` | `scripts/make_priors.py [--dataset]` | built |
| O1 Prepare map | Reproject to UTM, 0.30 m pixels, overview pyramid, COG + manifest | `geoloc/offline/map_prep.py`, reader `geoloc/offline/map_store.py` | `scripts/preprocess_map.py` | built |
| O2 Adapt models | Fine-tune encoders on the map | – | – | not built (pretrained DINOv2) |
| O3 Encode map | DINOv2 ViT-S/14 (registers) feature grid, PCA 384→128, L2-normalised fp16 | `geoloc/offline/features.py` | `scripts/encode_map.py` | built |
| O4 Multi-scale | Grids per cell size (thermal 4 / 8 / 16 m, rgb and gray stores); adaptive level choice per image | `geoloc/offline/features.py`, `geoloc/coarse/levels.py` | `scripts/encode_map.py` | built |
| O5 Localizability map | Where matches can be trusted | – | – | not built |
| O6 Store | `.npy` memmaps + `manifest.json` per site | `geoloc/offline/features.py` | – | partial (no Zarr / checksums) |
| 1 Normalise | Photo → top-down, north-up, map resolution | `geoloc/normalize.py`, `geoloc/geometry/` | `scripts/check_normalisation.py` (check) | built (nadir, no distortion) |
| 2 Crop | Search region: prior ± (5 km + ½ footprint) (`prior_disc`) or the whole map (`whole_map`, the unbiased reference on small maps) | `geoloc/coarse/window.py` | `uv run bench run experiments/final.yaml` | built |
| 3 Coarse | Heading offsets (`coarse.rotation`), masked cosine `conv2d` (tiled for large windows), NMS top-10, signals, truth-rank diagnostics; optional query self-centring (`coarse.query.center`, in progress) | `geoloc/coarse/`, `geoloc/eval/diagnostics.py` | `scripts/benchmark.py --stages coarse` | built (no FFT yet) |
| 4 Verify | Per candidate: matches (SuperPoint + LightGlue, LoFTR, MINIMA-LoFTR or SIFT) + MAGSAC++ fit (homography / affine / similarity), plausibility checks, optional CLAHE and polarity hedge, centre refinement; re-ranks the coarse top-K ([docs/FINE.md](docs/FINE.md), [docs/MATCHERS.md](docs/MATCHERS.md)) | `geoloc/verify/` | `scripts/run_verify.py` (EO), `scripts/benchmark.py --stages ...,verify` (thermal) | built; thermal: MINIMA-LoFTR best so far (thermal_quick), dev run pending |
| 5 Confidence | Calibrated P(error band) from coarse + verify + context signals (GBM or logistic, isotonic); thermal gate groups `coarse_v0`, `image`, `croptta`, `verify_v0` ([docs/GATE.md](docs/GATE.md)) | `geoloc/confidence/` | `scripts/train_confidence.py`, `scripts/benchmark.py --stages ...,confidence,decide` | built (no per-group calibration yet) |
| 6 Decide | Answer only if E[points] > 0, availability floors, a reason per image | `geoloc/decide/` (CSV format in `geoloc/io/output.py`) | `scripts/decide.py` | built |
| Evaluation | Competition score, Recall@K, grouped reports | `geoloc/eval/score.py`, `geoloc/eval/report.py` | `scripts/evaluate.py` | built |

Analysis scripts: `scripts/diagnose_offset.py`, `diagnose_decoys.py`, `diagnose_stripes.py`
(thermal failure diagnosis), `scripts/analyse_heading.py` (heading error),
`scripts/check_features.py` (feature-grid checks), `scripts/check_query_edges.py` (query edge
fill), `scripts/analyse_coarse_failures.py` (coarse failures, UAV-VisLoc). **How to run every script, in order:
[docs/SCRIPTS.md](docs/SCRIPTS.md).**

## Results so far (dev split only)

*Numbers of the old benchmark (tag `pre-bench-refactor`); the current benchmark is `bench/`.*

Scoring is the placeholder table in `configs/default.yaml` (< 100 m: +8, < 250 m: +4, < 500 m:
+2, beyond: −4, no match: 0); the organisers' GSD-normalised scoring is not published. Column
meanings: [docs/BENCHMARK.md](docs/BENCHMARK.md) (the old benchmark's definitions are in git history, tag `pre-bench-refactor`).

### Thermal-UAV (primary)

**Data and map.** 11,887 frames (DJI Matrice 4T thermal, 1280 × 1024, ~300 m AGL) over a
12.3 × 8.3 km reference map of Changsha, encoded with DINOv2 ViT-S/14 (registers) at 4, 8 and
16 m (PCA 384 → 128 keeps ~93 % of the variance). Orientation is confirmed (notebook 02:
`phi1` as given wins 94 % of frames with the polarity-free score).

**Coarse search, zero-shot** (`thermal_quick`, 466 dev frames, coarse only, adaptive level =
8 m for 97 %, heading ±4°):

| | prior disc | whole map |
|---|---|---|
| Recall@1 / @10 / @20 < 100 m | 13.7 / 29.4 / 38.2 % | 9.9 / 19.1 / 21.5 % |
| median rank of the true place among distinct places | 64.5 | 307 |
| median truth z-score | 2.69 | 2.49 |
| median time per frame (RTX 4060) | 1.37 s | 2.41 s |

The map is small, so the 5 km prior disc is always clipped, which leaks the truth location:
prior-disc numbers are optimistic and whole-map search is the unbiased reference
([docs/BENCHMARK.md](docs/BENCHMARK.md) §9, "Known bias").

**Why it fails** (notebook 05, PR #19): the cells of a thermal query share one direction in
feature space (|cos| to their own mean 0.73 vs 0.49 for map windows), and that direction lives
on lakes, featureless ground and the map's no-data border; 83–87 % of wrong top-1 answers are
water-like, low-texture or touch no-data (8 % of true places). The heat maps also carry stripes
at the map-encoding stride (18 cells).

**Next:** query self-centring (step 6a, experiments EXP-005 baseline / EXP-006 centred /
EXP-007 centred in the prior disc), then masking featureless map, then verification on thermal.

### UAV-VisLoc (legacy, EO)

Dev sites with the calibrated camera (01, 02, 06, 08, 09) and the locked test set (03, 04, 11) was
not evaluated. These numbers are kept for reference and are no longer protected.

| `quick` set (449 images) | EXP-000 SuperPoint + LightGlue | EXP-001 LoFTR |
|---|---|---|
| points / image (decide rule) | 4.788 | 5.176 |
| answer rate | 71.9 % | 73.9 % |
| coarse Recall@10 / @1 < 100 m | 74.4 % / 64.4 % | same |
| median time / image | 1.89 s | 3.84 s |

LoFTR vs SuperPoint + LightGlue: Δ +0.388 points/image (95 % CI +0.187 … +0.605). Coarse search
is the ceiling; low-texture images (water, bare fields) were the main failure
([docs/COARSE_FAILURES.md](docs/COARSE_FAILURES.md)); heading is solved by the rotation search
([docs/HEADING_ANALYSIS.md](docs/HEADING_ANALYSIS.md)).

## Code guide

Start with [geoloc/README.md](geoloc/README.md): what each folder does, the data flow, a
reading order and a glossary. Every subfolder has its own README.
