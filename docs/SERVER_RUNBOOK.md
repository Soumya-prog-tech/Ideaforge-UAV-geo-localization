# Server runbook: running benchmarks for the team

Experiments are written and smoke-tested on laptops; **all benchmark numbers come from one GPU
server**, so latency and compute can be compared across experiments. This page is everything
the person running them needs. Protocol and metrics: [BENCHMARK.md](BENCHMARK.md).

## Once: set up the server

Needs: an NVIDIA GPU with drivers, `git`, [uv](https://docs.astral.sh/uv/), ~45 GB of free
disk, internet access (Hugging Face, AWS for the DEM, GitHub for model weights).

```bash
git clone https://github.com/AerialRobotics-IITK/interiit15.0.git && cd interiit15.0
uv sync --all-groups
uv run python scripts/setup_data.py --smoke
```

**Already have the dataset?** Pass the extracted folder (the one containing `01/` … `11/`)
and nothing is downloaded or copied, it is linked into `data/UAV_VisLoc`:

```bash
uv run python scripts/setup_data.py --dataset /path/to/UAV_VisLoc --smoke
```

It must be the full dataset (6774 images, all 11 sites), not the 2 GB example. If you have
the zip instead, use `--zip /path/to/the.zip`.

`setup_data.py` does everything in one go: download and check the dataset, DEM, metadata,
maps, priors and feature grids, then a 10-image benchmark. It takes about an hour, most of it
the 17.6 GB download and map preparation. It is safe to re-run: finished steps are skipped. It
ends with:

```
=== [8] data hash
  605a8981132bfc93 (reference 605a8981132bfc93): MATCH
```

**MATCH is required.** A mismatch means the metadata or priors differ from everyone else's;
report it instead of benchmarking.

**GPU note:** the lock pins torch 2.6 + CUDA 12.4, which works on most GPUs (V100, A100, H100,
RTX 30/40). It has **no kernels for RTX 50-series / Blackwell** (compute capability ≥ 10). There,
install a CUDA 12.8 build into the venv and stop uv from undoing it:

```bash
uv pip install "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" --index-url https://download.pytorch.org/whl/cu128
# from then on: uv run --no-sync python ...
```

## Every time: run a benchmark

1. **Get the code** (an experiment branch, or `main` for the baseline):
   ```bash
   git fetch && git checkout exp/<name> && git pull
   uv sync --all-groups          # picks up new dependencies of the branch
   ```
2. **Check the GPU is idle** (`nvidia-smi`: no other jobs). Busy runs are flagged in the report.
3. **Run.** The command is in the experiment's PR / doc; the pattern is:
   ```bash
   uv run python scripts/benchmark.py --exp EXP-###                 # Thermal-UAV, thermal_quick
   ```
   Thermal-UAV is the default dataset; UAV-VisLoc (legacy) needs `--dataset uav_visloc --set quick`.
   For the baseline: `git checkout main && uv run python scripts/benchmark.py --exp <baseline>`
   (the dataset's `baseline_exp`: Thermal-UAV EXP-005, UAV-VisLoc EXP-000).
   Run the baseline again whenever `main` changes in a way that matters.
4. **Send the results back:**
   ```bash
   git add benchmarks/results_full.csv benchmarks/results.csv docs/experiments/EXP-###_<name>.md
   git commit -m "bench: EXP-### quick on <gpu>"
   git push
   ```
   The run rewrites the Results section of `docs/experiments/EXP-###_<name>.md`.

## Good to know

- **Sets:** `smoke` (10 images, minutes) only checks that it runs; `quick` (~450 images) is the
  comparison set; `dev_every3` (1344) confirms a winner; `dev_full` (4025) is every dev frame.
  Never use the test split.
- **Stage cache:** coarse and verify results are cached by config, data and the contents of their
  source files, so a code change re-runs them by itself. `--no-cache` forces a re-run (use it for
  official latency numbers).
- **Conflicts in `results_full.csv`:** it only grows; when two pushes collide, keep both rows, then run `uv run python -m benchmarks.summary` to regenerate the readable `benchmarks/results.csv` (do not merge that one by hand).
- **Where things are:** run outputs in `outputs/benchmark/<EXP-###>/<set>/`; data in `data/`; feature
  grids in `outputs/map_store/` (all git-ignored).
- **Windows only:** set `PYTHONUTF8=1`.
