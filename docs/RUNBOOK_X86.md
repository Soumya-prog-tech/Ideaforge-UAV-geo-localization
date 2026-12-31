# Runbook: the x86 test stage on a teammate's machine

Why: the kit's x86 twin needs CUDA 12.6 (NVIDIA driver >= 560) and the lead's laptop driver is older. This stage builds the x86 twin of the base image and
the team image on it, runs the kit's harness on the sample set and then on our converted development set with the two pan scenes as the map, and sends
back the run folders. Nothing is uploaded anywhere by these commands and nothing needs credentials.

> **Status** (stage numbers of `docs/SUBMISSION_PLAN.md`, section 11). The branch `feat/submission` holds the code, the serve loop and the team image's
> build context. **Sections 1-4 (prerequisites, twin + team image build, sample-set harness) can be run as soon as the lead has sent `models/`**
> (section 2); with no `preprocess/` the sample run answers `no_match` for every image, which tests the protocol and the start-up, not the accuracy.
> **Sections 5-6 need `code/preprocess` (stage S4: written, in the build of `code/`)**; the `models/` the lead sends may carry a test-only gate until the final serve settings are in (`TEST_ONLY_GATE.txt` inside).
> The **first runs of sections 5-6 may use the old RGB map** (the lead names where to get it); the two pan scenes are only needed for the comparison run.

## 1. Prerequisites (check before copying anything)

| Item | Needed | Check |
|---|---|---|
| OS / CPU | Linux x86_64 (Ubuntu 22.04/24.04 or Debian 12/13) | `uname -m` prints `x86_64` |
| NVIDIA driver | **>= 560** (CUDA 12.6), a GPU with >= 8 GB VRAM | `nvidia-smi` shows "Driver Version: 5xx.xx" with the number >= 560 and "CUDA Version: 12.6" or higher |
| Docker | Engine >= 24 **with the buildx plugin** | `docker version` (Server >= 24), `docker buildx version` |
| NVIDIA Container Toolkit | installed and registered with Docker | `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`, then `docker info \| grep -i runtimes` lists `nvidia` |
| Python | 3.8+ for the kit's scripts (they only use the standard library) | `python3 --version` |
| Disk | **>= 100 GB free** where Docker stores images and where you unpack | `df -h /var/lib/docker .` (x86 twin base ~12 GB, team image ~17 GB, the two scenes 23.5 GB, preprocess output ~4 GB, runs ~1 GB, build cache) |
| RAM | >= 32 GB recommended (16 GB minimum) | `free -g` |
| Network | needed once, to build the twin (apt, pip downloads). The harness runs the containers with `--network none`. | |

Quick GPU-in-Docker test (needs the image `nvidia/cuda:12.6.3-base-ubuntu22.04` or any CUDA 12 image, downloaded once):
`docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu22.04 nvidia-smi` must print the GPU table.

## 2. Get the code, the kit and the files only the lead can send

Work in one folder, `~/work/repo` below (the repository root). Three sources:

**a) The code: clone the branch `feat/submission` (nothing else is needed from git).**
```
mkdir -p ~/work && cd ~/work
git clone -b feat/submission <the team repository URL> repo
cd repo && git log --oneline -3                                  # later: `git pull` when the lead says so
python3 scripts/build_submission.py build                        # standard library only; writes submission/code/ and submission/image/ and scans them
```
`build` must print `scan: 0 hit(s)`. (Do not copy `submission/code` from the lead's machine: it is generated here from the branch, so both sides run the same files.)

**b) The organisers' kit: download it from the organisers' Drive yourself** (the link they gave the team; it is not in git and must never be committed or
re-shared outside the team). Unpack it so that the folder is `~/work/repo/team_kit/` (it contains `base/`, `harness/`, `interface/`, `starter/`, `docs/`). The git
ignore rules already keep `team_kit/` out of any commit. You do **not** need `uav-geoloc-base_jp6-arm64.tar.gz` or `base_image_oci/` for this stage: the x86
stage builds the twin from `team_kit/base/versions.env`; they are needed for the arm64 steps on the Jetson.

**c) The packs and the pan scenes.** `models.tar.gz` and `devset.tar.gz` come from the lead through a **private Drive folder** that also holds a `SHA256SUMS` file; download all three into one folder and run `sha256sum -c SHA256SUMS` there (every line must say OK) before unpacking. The pan scenes do **not** come from the lead's laptop: you get them from the same source the lead got the reference-2 data from (the lead sends you the link). None of this is in git (weights, UAV images and the organisers' map are never committed):

| File / folder (from the lead) | Size | Goes to | Needed for |
|---|---|---|---|
| `models.tar.gz` -> `submission/models/` (DINOv2 ONNX + weights, XoFTR, query transform Tungsten, the Thermal-UAV gate, `models_manifest.json`) | ~0.25 GB | unpack in `~/work/repo/submission/` so that the folder is `~/work/repo/submission/models/` | sections 4, 5 |
| `devset.tar.gz` -> `submission/devset/` (377 development frames in the kit's format: raw 16-bit PNGs + `metadata.csv`; the search centre is jittered, the true position is only in the `lat_gtruth` columns the harness uses for scoring) | ~40 MB | unpack in `~/work/repo/submission/` | section 5 |
| the two pan scenes from the reference-2 source (the lead sends the link): `268234921/BAND.tif` is scene A and `268234931/BAND.tif` is scene B; save them as `scene_a.tif` / `scene_b.tif`, 11.75 GB each; the lead gives you their sha256 | 23.5 GB | `~/work/repo/submission/map_pan/scene_a.tif` and `scene_b.tif` (use `cp`, not a symlink: Docker mounts the folder) | section 5 |
| `SHA256SUMS` (in the same private Drive folder; covers the two packs and the two scenes) | tiny | next to the downloads | `sha256sum -c SHA256SUMS` before use |

The lead creates the packs and uploads them to the Drive folder with (the packs hold only `models/` and `devset/`):
```
cd ~/INTER_IIT/interiit15.0
tar czf /tmp/models.tar.gz -C submission models
tar czf /tmp/devset.tar.gz -C submission devset
sha256sum /tmp/models.tar.gz /tmp/devset.tar.gz data/reference-2/268234921/BAND.tif data/reference-2/268234931/BAND.tif > /tmp/SHA256SUMS
```
Unpack: `cd ~/work/repo/submission && tar xzf /path/to/models.tar.gz && tar xzf /path/to/devset.tar.gz && mkdir -p map_pan` and copy the two scenes.

**Never copy or commit:** `credentials/`, `.git` from the lead, the lead's `data/`, `outputs/`, `weights/`, notebooks, `uav-geoloc-base*.tar.gz`. Do not publish the
packs or the scenes anywhere (organiser material for this competition). `runs/` and `submission/` are git-ignored, so `git status` stays clean.

## 3. Build the images (about 45 min for the twin, 10 min for the team image, mostly downloads)

```
cd ~/work/repo/team_kit
./base/build.sh x86                                                    # builds uav-geoloc-base:x86-twin (CUDA 12.6, cuDNN 9.3, TensorRT 10.3, Python 3.10)
./base/build.sh starter-x86 --context ../submission/image --tag uavloc:x86     # the team image on the twin (needs submission/image, stage S5)
docker run --rm --gpus all --entrypoint python3 uavloc:x86 -c "import torch,numpy,sklearn,cv2,rasterio,pyproj,scipy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, sklearn.__version__)"
```
Expected last line: `2.8.0+cu126 True 1.26.4 1.7.2`. Anything else (torch `False`, other versions) -> stop and send the output.

## 4. Harness on the sample set (interface test, a few minutes)

```
cd ~/work/repo/team_kit
python3 harness/make_sample_data.py ../sample/
python3 harness/evaluate.py --image uavloc:x86 --code ../submission/code --models ../submission/models \
    --map ../sample/map --dataset ../sample/dataset --out ../runs/sample
```
Expected: `READY` within the start-up limit, every image answered, `runs/sample/summary.json` without crashes or timeouts. (The sample set has no real scene: the score is meaningless; the
point is the protocol, the stdout discipline and the start-up.)

## 5. Harness on the converted dev set, two pan scenes as the map

The dev set is `submission/devset/`: 377 frames in the kit's format with a search centre that is **not** the truth (a seeded uniform draw within 5 km). The map is the two scenes in `submission/map_pan/`.
The first command also runs our preprocessing in the x86 image (`--run-preprocess`) and writes `submission/preprocess_pan/`; it takes the longest (expect 20-40 min on a mid-range GPU).
```
cd ~/work/repo/team_kit
# 5a. preprocess + 40 images, shuffled (first look)
python3 harness/evaluate.py --image uavloc:x86 --code ../submission/code --models ../submission/models \
    --preprocess ../submission/preprocess_pan --run-preprocess --map ../submission/map_pan \
    --dataset ../submission/devset --limit 40 --shuffle 1 --out ../runs/dev40
# 5b. all 377 frames, reusing the preprocess output (no --run-preprocess)
python3 harness/evaluate.py --image uavloc:x86 --code ../submission/code --models ../submission/models \
    --preprocess ../submission/preprocess_pan --map ../submission/map_pan \
    --dataset ../submission/devset --out ../runs/dev377
# 5c. determinism: the same frames in another order must give the same answers
python3 harness/evaluate.py --image uavloc:x86 --code ../submission/code --models ../submission/models \
    --preprocess ../submission/preprocess_pan --map ../submission/map_pan \
    --dataset ../submission/devset --shuffle 7 --out ../runs/dev377_shuffled
```
What good looks like: `score.json` accuracy score near **84** on the pan map (not 93; the old Pleiades map scored 93), answer rate about 85 %, a handful of wrong answers at most,
`preprocess.log` present in `submission/preprocess_pan/`, per-image time in `timing.csv` well under 30 s, and the answers of 5b and 5c identical per file. A much lower score or any crash/timeout: stop and send the run folder.

**Held-out frames:** the 123 frames of the held-out split are **not** part of this runbook. They are evaluated once, at the end, by the lead (`scripts/make_kit_devset.py --split test --confirm-test`).

## 6. What to send back

For each run (`runs/sample`, `runs/dev40`, `runs/dev377`, `runs/dev377_shuffled`) the files below, and the environment record:
```
cd ~/work/repo
for r in sample dev40 dev377 dev377_shuffled; do
  tar czf runs_$r.tar.gz --exclude='*.png' -C runs $r      # results.csv, score.json, timing.csv, runtime_profile.csv, serve.stderr.log, summary.json
done
{ date; uname -a; nvidia-smi; docker version; docker buildx version; docker images --no-trunc | head -20; df -h . ; free -g; } > environment.txt 2>&1
tar czf preprocess_pan_log.tar.gz submission/preprocess_pan/preprocess.log
```
Send: `runs_*.tar.gz`, `environment.txt`, `preprocess_pan_log.tar.gz`. **Do not send** `submission/preprocess_pan/` itself (several GB; the lead rebuilds it), the scenes, or the images.

## 7. If something fails

| Symptom | Likely cause / action |
|---|---|
| `could not select device driver "" with capabilities: [[gpu]]` | the NVIDIA Container Toolkit is not registered: `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `the --mount option requires BuildKit` | Docker without the buildx plugin: install Docker's own packages (`docker-buildx-plugin`) |
| the twin build stops on a download | network or disk full: rerun the same command (the layer cache is in `team_kit/base/.buildx-cache/`), check `df -h` |
| `torch.cuda.is_available()` is False in the image | driver < 560 or the runtime is missing: send `nvidia-smi` and `docker info` |
| `READY` never appears (start-up timeout 600 s) | send `runs/<run>/serve.stderr.log`; the TensorRT engine build is the first suspect |
| `no space left on device` in `/tmp` of the container | `/tmp` is 8 GB in memory by the SPEC; send the log, do not change the flags |
| the score is far below 84 | send `runs/dev377/results.csv`, `score.json`, `timing.csv`; do not rerun with different settings |
