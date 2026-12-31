# Final pan preprocess on the laptop (both reference-2 scenes), ready to copy to the Nano

Goal: `submission/runs/pan_final/preprocess/` = the output of the current `code/preprocess` and `models/` on the mosaic of scene A + scene B (SPEC 4-5: the frozen `preprocess/` must come from the
frozen code and models). Everything below is run by you (GPU, long); the code and the checks are prepared.

## State (checked 2026-11-08)
- `submission/code` rebuilt from the committed HEAD **79b88095c04a2c0010f6b5cd7bf89fb19885e6b9** (clean tree; `code/BUILD_INFO.json` carries it; scan 0 hits; 64 modules, 536 kB).
- `submission/models`: the real gate (`purpose: ship`, `trained_on: thermal_uav`, `train_run` TU_ee30 / thermal_dev_every3 / 2765 frames / commit d0fe11d), no TEST_ONLY marker, no `trt_timing*.cache`.
- **What the manifest depends on (changed 2026-11-09, `geoloc/preprocess/provenance.py`).** `manifest.json` records `code.files` (sha256 of the geoloc modules the run LOADED, 26 of them, plus the entry point `preprocess`),
  `models.files` (sha256 of `models/torch/**`, the DINOv2 hub code and checkpoint: the only models the preprocess reads), `config.sha256` (only the config values it reads: features, map_prep, preprocess, seed, the coarse
  levels, the verify map GSD / kind) and `code.git_commit` (informational; there is no git in the container, the value comes from BUILD_INFO). So the **gate, the query transform Tungsten, the XoFTR weights, timing caches and serve-only code or config
  changes do NOT make a preprocess stale**; a change to the DINOv2 files, to a loaded module or to one of those config values does, and `final_preprocess_check.py output` says which. (A manifest written before this change has no
  `code.files` and fails the check: run the preprocess again.) Validated on the CPU with the built code (synthetic two-scene map, two runs, threads 4 and 2): 13 of 13 files identical, `final_preprocess_check.py output` passes.
- Prepared (empty): `submission/runs/pan_final/{code,models,map,dataset -> links, preprocess/}`; `map/` = **hard links** to the two scenes (`ln data/reference-2/268234921/BAND.tif $R/map/scene_a.tif`, `.../268234931/BAND.tif` -> `scene_b.tif`; same filesystem, no extra space). Symlinks do not work here: the harness mounts only this folder, so a link to `data/reference-2` dangles inside the container (first attempt: `no GeoTIFF under /data/map`, exit 1 after 2 s).

## 1. Can the x86 container run on this laptop? Only with a laptop-only shim (measured; the first version of this section was wrong)
Driver 550.163.01 (CUDA 12.4), Docker 29.7.2 (containerd image store, CDI enabled), NVIDIA Container Toolkit 1.20.0.
- The "driver >= 560" in our notes came from the CUDA 12.6 images' `NVIDIA_REQUIRE_CUDA` variable (`cuda>=12.6 brand=...,driver>=470,<471 ... 550,<551`), which `nvidia-container-cli` checks in legacy mode.
  **On this machine it is not enforced.** Docker 29 injects the GPU through CDI for `--gpus all`, and CDI does not evaluate that variable.
- Test with the harness's own flags (`--rm --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --gpus all`) on `nvidia/cuda:12.6.3-base-ubuntu22.04`:
  `nvidia-smi -L` prints the RTX 4060 **without** `NVIDIA_DISABLE_REQUIRE`; the same with `-e NVIDIA_REQUIRE_CUDA="driver>=560"` (an unsatisfiable requirement) also starts, and with
  `-e NVIDIA_DISABLE_REQUIRE=1` too. So `NVIDIA_DISABLE_REQUIRE` is not needed here.
- `team_kit/harness/evaluate.py` builds `docker run` itself: fixed `RUN_FLAGS` + `--gpus all` (or `--runtime nvidia` on a Tegra) + mounts + `--entrypoint /data/code/preprocess <image>`. **No environment variable can
  be passed without editing the kit**; had it been needed, the options were `ENV NVIDIA_DISABLE_REQUIRE=1` in a throw-away derived image (never the shipped one) or `disable-require = true` in
  `/etc/nvidia-container-runtime/config.toml` (root, host-side, driver untouched). Neither is needed.
- **The real blocker (found by running torch in `uavloc:x86`, 2026-11-08):** `torch.cuda.is_available()` is False with `Error 804: forward compatibility was attempted on non supported HW`. The `nvidia-smi` test above could not
  show it (`nvidia-smi` does not load the CUDA driver library). The CUDA 12.6 twin ships `cuda-compat` 560.35.05 in `/usr/local/cuda-12.6/compat` and `/etc/ld.so.conf.d` lists that folder **before** the host's
  `libcuda`. Driver 550 is older than the 12.6 toolkit, so CUDA uses the forward-compat library, which is supported only on datacenter GPUs (the organisers' H100 / A100 class), not on a GeForce laptop.
  On a machine with driver >= 560 (a teammate's) the compat library is ignored; on a datacenter GPU with an older driver it is the intended path. So this is a laptop problem, and the **shipped image stays as it is**.
- **Laptop-only shim** (not for submission, not for the freeze): `uavloc:x86-laptop` = `uavloc:x86` + `rm -rf /usr/local/cuda-12.6/compat && ldconfig`, so the host driver's `libcuda` (injected by the toolkit) is used. Measured in it:
  torch 2.8.0+cu126, `cuda.is_available()` True, RTX 4060, fp16 matmul ok, TensorRT 10.3.0, numpy 1.26.4, scikit-learn 1.7.2. It changes only which `libcuda` is found (torch brings its own cudart / cuDNN), so the
  preprocess output of the shim is the output of the real image's code and models; the report must say "run in the laptop shim of uavloc:x86". The harness takes the image from `--image` (it cannot pass `-e LD_LIBRARY_PATH`). Files written by the container are owned by root (the harness has no `--user`): reading and rsync are fine; deleting needs `docker run ... rm` (end of section 4).

## 2. Disk (do this first: 51 GB free at the last check)
Images need about 15-18 GB (twin ~10, team image ~6-8, estimates) and the run needs scratch for the stretched scenes + temporary mosaic + COG (the earlier pan run finished with 63-68 GB free; the scratch peak was
not logged; assume 20-25 GB) plus the 4.6 GB output.
```
cd ~/INTER_IIT/interiit15.0-submission
df -h / | tail -1                       # want >= 45 GB after the images are built; if not: docker builder prune -f   (and move or delete old run folders yourself)
```

## 3. Build the x86 images (long, network; about 45 min + 10 min)
```
cd ~/INTER_IIT/interiit15.0-submission
team_kit/base/build.sh x86                                                                          # uav-geoloc-base:x86-twin
BUILDX_NO_DEFAULT_ATTESTATIONS=1 team_kit/base/build.sh starter-x86 --context submission/image --tag uavloc:x86
df -h / | tail -1
# pre-flight, same flags as the harness: the GPU and the imports inside the image (a minute)
# laptop only (driver 550 < 560, GeForce): a copy of the image without the CUDA forward-compat library, see section 1. Skip this on a machine with driver >= 560 and use uavloc:x86 below.
printf 'FROM uavloc:x86\nRUN rm -rf /usr/local/cuda-12.6/compat && ldconfig\n' | BUILDX_NO_DEFAULT_ATTESTATIONS=1 docker build -q -t uavloc:x86-laptop -
docker run --rm --gpus all --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --entrypoint python3 uavloc:x86-laptop -c \
 "import torch,numpy,sklearn,rasterio,cv2,pyproj,scipy,yaml; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), numpy.__version__, sklearn.__version__); x=torch.randn(1024,1024,device='cuda',dtype=torch.float16); print('matmul ok', bool((x@x).float().isfinite().all()))"
```
Expected: `2.8.0+cu126 True NVIDIA GeForce RTX 4060 Laptop GPU 1.26.4 1.7.2` and `matmul ok True` (measured with the shim). With the unmodified `uavloc:x86` on this laptop the same line fails with Error 804 (section 1). If it fails with the shim too, stop and send the output, use section 5 (direct) and do the container test once on a machine with driver >= 560.

## 4. The preprocess, through the harness (about 55 min: the last run took stretch 17 + mosaic 19 + features 21 min; GPU free)
`--preprocess` is the new empty folder; with `--run-preprocess` the harness mounts it writable at `/data/preprocess`, so the output lands there. After the preprocess the harness serves 3 frames from the new output
(a first check that the whole chain starts in the container; the engines are built in the container at start-up).
```
cd ~/INTER_IIT/interiit15.0-submission
R=submission/runs/pan_final
{ echo "git HEAD $(git rev-parse HEAD)"; cat submission/code/BUILD_INFO.json; df -h / | tail -1; \
  python3 team_kit/harness/evaluate.py --image uavloc:x86-laptop --code submission/code --models submission/models \
    --preprocess $R/preprocess --run-preprocess --map $R/map --dataset submission/devset --limit 3 --out $R/harness; } 2>&1 | tee logs/pan_final_preprocess.log
tail -n 5 $R/preprocess/preprocess.log
```
Delete a failed attempt (root-owned files): `docker run --rm -v $PWD/$R:/x --entrypoint sh uavloc:x86-laptop -c 'rm -rf /x/preprocess/* /x/preprocess/.work'`.

## 5. If the container does not work: the same preprocess directly (same code, same /data-like layout, same folder)
```
cd ~/INTER_IIT/interiit15.0-submission
R=submission/runs/pan_final
CUDA_VISIBLE_DEVICES=0 UAVLOC_DATA=$PWD/$R .venv/bin/python $R/code/preprocess 2>&1 | tee logs/pan_final_preprocess_direct.log
```
Then the container test must be done once on another machine (driver >= 560), as `docs/RUNBOOK_X86.md`. (Use either section 4 or 5 for the final folder, not both.)

## 6. Checks (CPU, a minute)
```
cd ~/INTER_IIT/interiit15.0-submission
R=submission/runs/pan_final
.venv/bin/python scripts/final_preprocess_check.py output $R --code submission/code --models submission/models        # must end: ALL CHECKS PASSED
```
It checks: the log ends with `PREPROCESS OK` and has no FAILED / Traceback; `scene_a.tif` and `scene_b.tif` are in the log and in `manifest.json`; the manifest is valid for `submission/code` and `submission/models` (its recorded code files, `models/torch` files and config values hashed again: see State), its commit is clean (and, when it differs from
`code/BUILD_INFO.json`, the output says so: fine while the validity check passes); no `.work`; the expected top level; no clock values; then it prints every file with its size and the total
(expected about 4.5 GiB: features 4.2, serve map 0.3).

## 7. Serve check on the new output: the same first 20 frames as `e2e_final` (laptop, GPU, about 3 min + start-up)
```
cd ~/INTER_IIT/interiit15.0-submission
R=submission/runs/pan_final
.venv/bin/python scripts/serve_e2e.py --root $R --dataset submission/devset --out $R/e2e_20 --limit 20 --python .venv/bin/python 2>&1 | tee logs/pan_final_e2e20.log
.venv/bin/python scripts/final_preprocess_check.py serve $R/e2e_20 submission/runs/pan/e2e_final --max-m 5
```
`e2e_final` ran all 377 frames in file order, so `--limit 20` (no shuffle) is the same 20 frames. Expected: the same statuses and positions within a few metres. The old `pan/preprocess` was made before the thread pin and
by an earlier code version, so a feature value can differ by one float16 step: a different peak order on a very close call is possible; the checker names every frame that changed, and a status change is a failure to look at,
not an automatic reject (compare with the seconds and the score in `$R/e2e_20/score.json`).

## 8. Copy ONLY the new preprocess folder to the Nano (replacing `team/preprocess_pan`, old one kept as `preprocess_pan_old`)
```
NANO=<user>@<nano-host>                         # your ssh target
R=submission/runs/pan_final
# 1) on the Nano: keep the old one (stops if a backup already exists, so it is never overwritten)
ssh $NANO 'cd ~/nano_bundle/team && if [ -e preprocess_pan_old ]; then echo "preprocess_pan_old exists: stop"; exit 1; else mv preprocess_pan preprocess_pan_old && mkdir preprocess_pan; fi'
# 2) copy the new output (the files are root-owned here because the container wrote them: no owner / group on the Nano)
rsync -rlt --no-owner --no-group --chmod=Du=rwx,Dgo=rx,Fu=rw,Fgo=r --partial --info=progress2 $R/preprocess/ $NANO:nano_bundle/team/preprocess_pan/
# 3) verify byte for byte (hash list made here, checked there)
( cd $R/preprocess && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > /tmp/pan_final.sha256
ssh $NANO 'cd ~/nano_bundle/team/preprocess_pan && sha256sum --quiet -c -' < /tmp/pan_final.sha256 && echo "NANO COPY OK"
```
Only `preprocess/` moves; `team/code` and `team/models` on the Nano are whatever `make_nano_bundle.sh` put there (check they are the current ones before the Nano run: that script's default models folder is
still `submission/models_testonly`, i.e. the TEST-ONLY gate; run it as `MODELS_DIR=submission/models PRE_PAN=submission/runs/pan_final/preprocess bash scripts/make_nano_bundle.sh` to refresh code + models + preprocess together).
Keep `preprocess_pan_old` until the new one has been served on the Nano (`docs/RUN_NANO.md` section 5 with the same 20 frames).
