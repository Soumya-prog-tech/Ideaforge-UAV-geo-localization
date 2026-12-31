# Freeze checklist (SPEC sections 4 and 5)

What to do between "the map is released" and "the freeze value is submitted", in order. Everything marked **[run on the NX]** or **[needs the organisers' map]** cannot be done earlier.
Paths: `K=team_kit`, `S=submission`. The freeze can be made once: a rebuilt image gets another digest (SPEC section 5, step 4), so rehearse on a throwaway copy first and never run the real
`freeze.py` before every box below is ticked.

## 0. Open decisions (blocking)
| item | state |
|---|---|
| XoFTR fine-tune licence (`models/xoftr.ckpt` is a fine-tune of the XoFTR weights on UAV-VisLoc pairs) | **decision pending, the owner's**; facts in `docs/LICENCE_FACTS.md`; ship the original-weights fallback if the answer is no |
| the final `SOFT_S` / `HARD_S` | 29.0 / 29.0 now; proposal in section 6 below, to be replaced by the Nano / NX measurement |
| GPU preprocess repeat-run check (section 3) | CPU path is byte-identical; the GPU path needs one go-ahead run |

## 1. Build flags for the team image
`freeze.py` checks that the image is linux/arm64 and sits on the published base (by layers). The digest must not depend on build time, so no provenance / SBOM attestation may be attached.
- `team_kit/base/build.sh` (starter path) runs `docker buildx build --builder default --platform ... --load`; it passes no `--provenance` or `--sbom` flag and the kit docs do not mention them.
- **Unverified, to check on the build machine:** with a recent Docker using the containerd image store, buildx adds a provenance attestation by default. Build with the documented switch
  `BUILDX_NO_DEFAULT_ATTESTATIONS=1 team_kit/base/build.sh starter-arm64 --context submission/image --tag uavloc:arm64 --export`
  (equivalent to `--provenance=false --sbom=false` on a direct `docker buildx build`).
- Check afterwards: `docker save uavloc:arm64 | tar -tf - | grep -c blobs` is the same number of blobs a plain `--provenance=false` build gives, `index.json` has one manifest
  (`docker save uavloc:arm64 | tar -xO index.json | python3 -m json.tool`), and `docker buildx imagetools inspect` (when the image is in a registry) shows no `attestation-manifest`.
- Build once, on one machine, and keep that tar: the freeze reads the image from `docker save`; do not rebuild after `freeze.py` ran.
- `docker history --no-trunc <image> | python3 scripts/build_submission.py check -` must give 0 hits (names, paths) before the freeze.

## 2. Pinned dependencies
The image installs: torch 2.8.0 / torchvision 0.23.0 (wheel URLs with sha256 in the Dockerfile), numpy 1.26.4, OpenCV 4.10.0.84 (build args), and `configs/serve/image/requirements.txt`
(rasterio 1.4.4, pyproj 3.7.1, PyYAML 6.0.3, scipy 1.15.3, scikit-learn 1.7.2, joblib 1.6.0, pandas 2.3.3). pip resolves their dependencies (e.g. `affine`, `attrs`, `certifi`, `click`,
`click-plugins`, `cligj`, `pyparsing`, `python-dateutil`, `pytz`, `tzdata`, `threadpoolctl`, `six`) at build time, so two builds on different days can differ. To pin them:
1. on the **Nano** (or in the arm64 image on the x86 twin), after the image works: `docker run --rm --entrypoint python3 uavloc:nano -m pip freeze > nano_pip_freeze.txt`
2. compare with `configs/serve/image/requirements.txt`: every package of the freeze that is not in it is a transitive dependency; check that torch / numpy / OpenCV lines equal the build args;
3. write the transitive ones (only those) into `submission/image/constraints.txt` as `name==version` and make the Dockerfile pass `PIP_CONSTRAINT` for the extra packages; rebuild;
4. `pip freeze` of the rebuilt image must equal `nano_pip_freeze.txt` line by line (diff empty).
Status: **not done** (no Nano pip freeze exists yet; `~/INTER_IIT/nano_runs` is absent). The sklearn version is also checked at run time (`ServeGate.load`, `build_submission.IMAGE_SKLEARN`).

## 3. Preprocess: the second run must give the same result (SPEC section 4)
The organisers run `code/preprocess` again on their hardware. Measured with `scripts/preprocess_determinism.py` (two runs of the frozen code on a synthetic two-scene map, same root path,
CPU only, `OMP_NUM_THREADS` 4 and 2 given to the two runs): **13 files, all identical** (only the log differs, by its time stamps and durations). The first version of the program
was **not** repeatable; what it was and what was done:

| source of difference | seen as | fix |
|---|---|---|
| math thread count (BLAS / torch reductions: the PCA covariance, CPU matmuls) | 1186 of 3.2 M float16 feature values differ by 1 ulp (4.9e-4) with 4 vs 2 threads; the stats arrays and manifests follow | `determinism.fix_threads(4)`: the preprocess pins OMP / MKL / OpenBLAS / NumExpr threads, `threadpoolctl` and `torch.set_num_threads` to the constant `THREADS = 4`, whatever the host or the environment says |
| time stamps in stored files | `created` in `map/manifest.json`, per-level `seconds` in `features/manifest.json`; the map statistics key hashes that entry, so `features.stats/*.npz` differed too | `record_times = False` in the preprocess (`geoloc.offline.map_prep.build_manifest`, `write_feature_grids`): times go to `preprocess.log` only. The benchmark and other callers keep the old behaviour (default true) |
| absolute paths inside manifests (`map_dir`, `weights_file`) | equal under `/data` on every run, different when a test uses a different root per run | none needed in the real run; the test script uses one root path for every run (as `/data`) |
| file order | none: scenes are sorted by (valid area, relative path); `find_scenes` sorts | -- |
| random numbers | none: PCA sample and torch use the constant seed from the config | -- |
| zip / TIFF headers | none seen: `np.savez` writes no member time stamps here and GDAL adds no `TIFFTAG_DATETIME`; the comparison tool reports "metadata only" when only a header differed | -- |
| `preprocess.log` | time stamps and durations by design; compared with them removed (`normalise_log`) | kept: it is a log |

**What can still differ on other hardware** (for a question to the organisers; our same-hardware guarantee is byte-identical, the cross-hardware one is "equal up to float16 rounding"):
1. GPU model / driver / CUDA / cuDNN / TensorRT: the encoder runs in fp16 on the GPU; different kernels (even on the same architecture with another driver or library build) round differently,
   so a feature value can change by one float16 step (about 1e-3 at 0.5) in a small fraction of cells. The consequence for localisation is none that we measured (the check on the old map gave
   cell cosine 0.98 between two stores that differed in the PCA basis; one rounding step is far below that), but the files are **not** byte-equal.
2. CPU model: BLAS picks AVX2 / AVX-512 / NEON kernels with different accumulation order even at the same thread count; the PCA basis (float64 eigendecomposition) can then differ in the last bits.
3. Library versions: GDAL / PROJ (warping, reprojection of scenes to UTM), rasterio, numpy / OpenBLAS, scikit-learn: pinned inside the image (section 2), so the same image removes this.
4. Fewer than 4 cores: the result does not change (the count is a constant, not the core count), only the time.
**Questions for the organisers:** (a) is "the same result" byte-equal or equal within a tolerance (and which: features, final positions)? (b) is the second run on the same GPU architecture as the
first? (c) does the check compare `preprocess/` files or only the final scores of serve? Until answered we state in `DECLARATIONS.md`: byte-identical on identical hardware and image, float16-rounding
differences otherwise, final answers unchanged on our dev runs.

**Open: the GPU path.** The CPU encoder path is proven byte-identical; the GPU path (the one the real run takes) should be checked once, same machine, two runs (about 3 min each on the 4060), GPU free:
```
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/preprocess_determinism.py --code submission/code --models submission/models --runs 2 --threads 4 2 --gpu --json outputs/preprocess_determinism_gpu.json
```
(`submission/code` must be rebuilt first: `.venv/bin/python scripts/build_submission.py build --out submission`; it contains `record_times` and `fix_threads` only after that.)
Exit 0 and "ALL IDENTICAL" is the pass; if only the `.npy` features differ on the GPU, send the report: the next step is `torch.use_deterministic_algorithms` for the attention kernel.

**When is a preprocess stale? (2026-11-09)** SPEC section 5: "the frozen `preprocess/` must be the output of the frozen `code/preprocess` and `models/`". We read this as: of what `code/preprocess` actually reads. The manifest therefore fingerprints
only that (`geoloc/preprocess/provenance.py`): the loaded geoloc modules + the entry point, `models/torch/**`, and the config values the preprocess reads. A new gate, a new query transform Tungsten, NX timing caches, serve-only code and config changes
leave it valid, and `scripts/final_preprocess_check.py output` proves it by hashing again. Declare this reading in `DECLARATIONS.md`; if the organisers read it as "the whole `models/` folder" the only cost is one more preprocess run (about an hour).

## 4. Clean `code/`, `models/`, `preprocess/` (SPEC section 5, step 1)
`freeze.py` only warns about `__pycache__`, `.git`, `.ipynb_checkpoints`, `.pytest_cache`, `.DS_Store`, `Thumbs.db`. Our own list, all must be absent or empty of these:
- `code/`: built by `scripts/build_submission.py build` (no `.git`, tests, notebooks, docs, scripts, byte-code, deny-list files); `sys.dont_write_bytecode` is set in `code/run` and `code/preprocess`.
  `find code -name __pycache__ -o -name '*.pyc' -o -name '.git*'` prints nothing.
- `models/`: from `scripts/build_models.py`, ship gate: no `TEST_ONLY_GATE.txt`, no `*.smoke*`, **no `trt_timing*.cache` made on the Nano** (section 5), no `*.plan` (engines are built at start-up,
  device and TensorRT version specific), no `*.joblib` except `gate.joblib`. `scripts/build_submission.gate_problems` refuses a gate without `purpose: ship` and `train_run`.
  `find models -type f | sort` is compared with the files listed in `models/models_manifest.json`.
- `preprocess/`: only what `code/preprocess` wrote, from the released map: no `.work/`, no test outputs, no leftovers of the synthetic test map. Run it into an **empty** folder.
- Deny-list: `python3 scripts/build_submission.py check code models preprocess` (with `scripts/submission_denylist.local.txt` present) -> 0 hits; also on the `freeze.py` output: `... check frozen/solution.tar`.
- Symlinks are stored as the files they point to: make no symlink in these folders that points to data outside them (the dev run roots use symlinks; the freeze root must not).

## 5. NX timing caches (SPEC section 3.1) **[run on the NX]**
TensorRT builds the engines at start-up (not timed, at most 10 min). A timing cache makes two builds choose the same kernel tactics and shortens the build; it is valid only for the same GPU
and TensorRT version. Caches from the Nano must **not** ship (a cache from another device is ignored without an error, which would silently remove the benefit and hide the problem):
`ls submission/models | grep cache` must be empty until the NX caches exist.
1. On the NX, in the real container, at the power mode of the evaluation (15 W), as `docs/RUN_NANO.md` section 9.2: `UAVLOC_TIMING_CACHE_OUT=/out` with `-v $PWD/caches:/out` and `rm -rf /tmp/trt`
   first (start-up builds all engines, writes `trt_timing.cache` and `trt_timing_xoftr.cache`, exits when stdin closes). Run it for both XoFTR variants that ship (trt_fp32 only: one pass).
2. Copy both into `models/` **before the freeze** (`scripts/build_models.py ... --timing-cache caches/trt_timing.cache --xoftr-timing-cache caches/trt_timing_xoftr.cache`, or `cp`), then
   `sha256sum models/trt_timing*.cache` into the freeze notes.
3. Start the server twice (fresh `/tmp` each time). Both start-ups must log `timing cache: read trt_timing.cache` (encoder) and `timing cache: read trt_timing_xoftr.cache` (each of the three XoFTR parts);
   record `locator ready` / `ready after` of both: the second (cache read) must not be slower than the first and must be well under 10 min; the first without caches is the worst case to report.
4. The answers of the two start-ups on the same 20 frames must be identical (`scripts/serve_determinism.py` or `docs/RUN_NANO.md` 9.3).
5. The freeze happens after step 2 (the caches are part of `models/`): any rebuild of the caches means a new `solution.tar`.

## 6. Deadline margin (SPEC section 3.5) **[Nano / NX numbers pending]**
The 30 s limit counts from the moment the harness sends the row to the arrival of the RESULT line. `serve` logs, for every image, a `MARGIN` line: own total, seconds to the 30 s limit, seconds over the
hard limit, write time and, when the hard timer ended the image, `alarm_lag` (how long after the timer Python ran the signal handler: a signal waits for the C / TensorRT call that is running).
`scripts/deadline_margin.py RUN... --target 29.5` turns runs into a proposal: `HARD_S = target - overhead p99 - lag - 0.25 s`, `SOFT_S = HARD_S - candidate p99 - finalize p99 - write p99`.
Laptop (RTX 4060, **not** the target) on `submission/runs/pan/e2e_final` (377 frames, final serve config): harness seconds mean 2.58, p99 8.15, max 8.88, none over 30 s;
harness minus server time p99 5 ms; verify candidate p50 0.12 / p99 0.57 / max 0.62 s; gate + fine frame p99 0.055 s. No timeouts happened, so no `alarm_lag` was measured: the bound used is the largest
candidate (0.62 s). **Proposal on this data: HARD_S 28.6, SOFT_S 28.0** (now 29.0 / 29.0: worst case 29.0 + 0.62 + 0.005 = 29.63 s, under 30 but with 0.37 s of margin).
Not changed. The Nano / NX run (`docs/RUN_NANO.md` 9.6: a 40-frame run with deadlines cut to 1.0 / 1.5 s gives the real `alarm_lag`) replaces the bound; candidates are about 8x slower there, so expect a
smaller HARD_S. Rule for the final value: p99 of (answer time) < 29.5 s on the NX at 15 W with the proposal's formula, and a late answer (30-60 s) is `no_match`, so a too-high HARD_S costs the answer, not more.

## 7. Freeze commands
After sections 1-6, on the machine that holds `frozen/`'s inputs (`myteam/{code,models,preprocess}` and the image):
```
python3 tools/freeze.py myteam/ --check-base                                  # BASE OK (only once, on the device that has the base)
python3 tools/freeze.py myteam/ --image uavloc:arm64 --team <TEAM_ID> \
    --public-datasets "UAV-VisLoc; Thermal-UAV; KAIST and MegaDepth (through the original XoFTR weights); Copernicus GLO-30 DEM" \
    --preprocess-hardware "<GPU, CPU, RAM, driver of the machine that ran code/preprocess>"
python3 tools/freeze.py myteam/ --check <FREEZE_VALUE>                        # must say the value agrees
python3 harness/evaluate.py --submission myteam/ --freeze-value <FREEZE_VALUE> --map map/ --dataset <dev set> --run-preprocess
```
- `--preprocess-image` only when preprocessing uses another image (we use the serve image: omit it).
- `--team` is the organisers' team id; `<TEAM_ID>` is not in this repo. **Check the `--public-datasets` text against `DECLARATIONS.md`.** Copernicus DEM: `code/` contains `geoloc/io/dem.py` and `geoloc/geometry/dem_height.py`; keep the entry only if the submitted serve path reads a DEM (not checked here: grep the serve import closure and the config), otherwise remove it.
- Submit the printed freeze value, copy `frozen/` to a second disk, never rebuild (SPEC section 5, step 4).

## 8. Storage (SPEC section 5: image layers added to the base + `solution.tar`)
| part | size | state |
|---|---:|---|
| `code/` | 0.53 MB | measured (`build_submission build`: 64 modules, 10k lines) |
| `models/` | 266.2 MB | measured (ship gate build, 197 files) |
| `preprocess/` | about 51 GB for a 100 x 100 km map (scaled from 0.14 GB per 27.5 km2: features 8 m + 16 m grids and the 1.2 m serve map) | **estimate**; measure with the synthetic 100 km dry run (S4) and the real map |
| image layers added to the base | to be measured | `docker history uavloc:arm64`, uncompressed sizes of the layers above the base (torch 2.8.0 wheel and its CUDA libraries dominate); `docker image inspect` size minus base size |
`preprocess/` dominates the second tie-breaker. If it has to shrink: only the features at the levels the coarse search really uses, `use_dim`, a coarser serve map. Not changed.

## 9. `DECLARATIONS.md` items (from `docs/LICENCE_FACTS.md`)
- XoFTR code: Apache-2.0 (Onder Tuzcuoglu et al.), vendored, inference only, `geoloc/verify/xoftr_net.py`. DINOv2 code and weights: Apache-2.0 (Meta).
- XoFTR weights: the shipped `models/xoftr.ckpt` is a fine-tune of the original XoFTR weights (trained on KAIST and MegaDepth) on pairs built from UAV-VisLoc (drone photos on Google Earth maps) rendered to
  pseudo-thermal. **The licence statement for the fine-tune is the owner's decision (pending); if there is no clearance, ship the original weights (lower score, measured in the EXP table).**
- Trained / fitted on public data: the gate (Thermal-UAV `thermal_dev_every3`, scikit-learn 1.7.2), the query transform Tungsten (`query_transform/all.npz`: pairs from the organiser's map and Thermal-UAV).
- Public datasets (`--public-datasets`): UAV-VisLoc, Thermal-UAV, KAIST, MegaDepth (via the weights).
- Preprocessing: automatic, deterministic on identical hardware (section 3), what can differ elsewhere (section 3 list).
- No organiser data, held-out frames, credentials or team / person names in code, models or image (deny-list scan, section 4).

## 10. Final tick list (before `freeze.py`)
- [ ] fine-tune licence decided and `DECLARATIONS.md` written
- [ ] image built with attestations off (section 1), `docker history` scan 0 hits, pip freeze equals the pinned list (section 2)
- [ ] `code/` rebuilt from the final commit, deny-list scan 0 hits, no byte-code (section 4)
- [ ] NX timing caches in `models/`, both logged as read on a second start-up (section 5)
- [ ] `SOFT_S` / `HARD_S` set from the NX measurement (section 6)
- [ ] `preprocess/` produced by the frozen `code/preprocess` from the released map into an empty folder; log present; GPU repeat check passed (section 3)
- [ ] storage measured and reported (section 8)
- [ ] a rehearsal of `freeze.py` + `evaluate.py --submission` on a throwaway copy passed (never on the real map before its release)
- [ ] `frozen/` backed up on a second disk, freeze value submitted
