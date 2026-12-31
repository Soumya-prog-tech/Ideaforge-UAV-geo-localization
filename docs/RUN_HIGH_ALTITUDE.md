# Running the final pipeline on the high-altitude set

What and why: `docs/HIGH_ALTITUDE_PLAN.md`. Data analysis: `notebooks/11_high_altitude_data.ipynb`. Everything here runs from the
repository root on branch `feat/high-altitude` (or main once merged).

## 0. Before the first preprocess
- Windows Fast Startup off (otherwise Windows may discard what Linux wrote to the SSD): in Windows, Control Panel > Power Options >
  Choose what the power buttons do > Change settings that are currently unavailable > untick "Turn on fast startup", or
  `powercfg /h off` in an administrator Command Prompt.
- The SSD is mounted (it is not after a reboot): `udisksctl mount -b /dev/nvme0n1p3` (or open "Windows-SSD" in the file manager), then
  `ls /media/soumya/Windows-SSD/geoloc/high_altitude` lists `preprocess`. Unmounted, `data/high_altitude_run/preprocess` points nowhere and the
  preprocess stops at once.
- The GPU is free (`nvidia-smi`) and nothing else large runs: the preprocess pins 4 threads and uses about 3-4 GB of RAM.

## 1. Inputs (done once, already in place; to rebuild them)
```
uv run python scripts/make_high_altitude_kit.py            # data/high_altitude_kit: images symlink + metadata.csv with the fake 5 km prior (seed 0)
R=data/high_altitude_run
SSD=/media/soumya/Windows-SSD/geoloc/high_altitude/preprocess
mkdir -p $R/map $R/code $SSD
for k in 1 2 3 4 5 6 7; do ln -sfn ../../high_altitude/satellite_patch_$k/BAND.tif $R/map/patch_$k.tif; done
ln -sfn ../../../artifacts/restored_midterm_models/models $R/models
ln -sfn $SSD $R/preprocess
uv run bench config experiments/high_altitude.yaml --out $R/code/config.yaml      # the preprocess must read exactly the run's config
```
`data/high_altitude_run` is the /data layout of the competition preprocess (`map/`, `models/`, `code/config.yaml`, `preprocess/`).

## 2. The preprocess (you run it: GPU, about 2 h, peak about 60-80 GB on the SSD, output about 15 GB)
```
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 UAVLOC_DATA=$PWD/data/high_altitude_run .venv/bin/python -m geoloc.preprocess.run 2>&1 | tee logs/high_altitude_preprocess.log
```
Interrupted? Continue with the stages that already finished: prefix the same command with `PREPROCESS_RESUME=1`.
Expected in the log: 7 scenes (patch_7 `nodata None`, treated as 0), a target grid of about 26 Gpx in EPSG:32642, features at 8, 16,
32 and 64 m, map statistics for the four levels, `serve map overviews [2, 4, 8, 16]`, and the last line `PREPROCESS OK`.
Mosaic rule (the shipped one): in an overlap the scene with the largest valid area wins, so patch 1 (2023) covers its overlap with
patches 2 / 3 (2024) where 22 frames lie.

## 3. Checks and the runs (you run them)
```
uv run bench run experiments/high_altitude.yaml --check          # must print: ok, the run can start
uv run bench run experiments/high_altitude.yaml --smoke          # 20 frames, about 3 min after the engines are built
uv run bench run experiments/high_altitude.yaml                  # all 500 frames (about 1 h)
uv run bench ui high_altitude                                    # the app's run page: where the run lost points
uv run bench ui --page trends                                    # the app's trends page (pick dataset ideaforge_high in the sidebar)
```
Every `bench run` uploads its bundle to MAOW-ir/Experiments (the saved Hugging Face login). In the per-band scores, look for: coarse recall
per level (`cell_m` 32 / 64 m are new), verify success at high altitude (`verify.gsd_mode: floor`), seconds per frame, declined frames.

## 5. The DINOv2 engine profile (run 253766: 14 frames failed)
Run 253766 lost 14 frames to `sequence length N is outside the engine profile (294, 9030)`. The coarse level is chosen from the nadir
footprint but the query canvas from the tilted one, so tilted frames get canvases of 97-123 cells (sequence 5 + n^2) against the engine's
n <= 95. A wider profile cannot be built here (n <= 135 needs ~5.4 GB of attention scratch; the build failed and the whole encoder fell
back to PyTorch), so the profile stays n <= 95 and a call beyond it runs on the PyTorch encoder (one `TRT FALLBACK encoder <frame>` line per
frame, counted in `fb=`) instead of failing the frame. d1 never needs more than 95, so it uses the same engine as before.
```
uv run bench run experiments/high_altitude.yaml        # the 14 frames answer; their log lines say "TRT FALLBACK encoder <frame>"
```
At start-up the log must NOT contain `TRT FALLBACK encoder: ... engine build failed` (that is the whole encoder on PyTorch).
