# Pan preprocess in the unmodified x86 image, on a teammate's machine (driver >= 560)

**Branch: `prep/pan-x86-teammate`** (this file). Everything below runs on the teammate's machine; nothing is pushed or uploaded by these commands.

## Why this run
- SPEC sections 4-5: the organisers re-run our `code/preprocess` in the preprocess image we name, on their own hardware, and check that it works and gives the same result.
- The lead's laptop (GeForce, driver 550) can only run the x86 image with a laptop-only shim (the CUDA forward-compat library removed; see `docs/RUN_PAN_FINAL.md` section 1).
  A machine with **driver >= 560** runs the **unmodified** image, which is the case the organisers' re-run is closest to.
- **The image is not built on the teammate's machine any more (2026-11-09).** It is the lead's exact image `team0000:preprocess-x86` (the unmodified `team0000:preprocess-x86`, retagged neutrally, the image the lead declares as the
  preprocess image in the freeze), sent as one tar and loaded with `docker load` (section 3): same bytes, same digest, no rebuild, no network.
- So this run answers three questions: (1) does `code/preprocess` work in the unmodified image, through the kit's harness, on both pan scenes; (2) does serve start in the
  container on its output; (3) do the answers on the 377 dev frames match the lead's laptop runs (same code and models, different GPU: small float16 differences are expected, the
  answers should be the same or nearly).

## 0. For the lead: what to send (private Drive folder, never public)
Run on the lead's laptop, from the submission worktree, AFTER `submission/code` and `submission/models` are the FINAL ones (clean build from the final commit; `BUILD_INFO.json` names it) and the final preprocess is done:
```
cd ~/INTER_IIT/interiit15.0-submission
cat submission/code/BUILD_INFO.json                     # note the commit; the teammate's repo checkout must contain it (section 2)
tar czf /tmp/code.tar.gz    -C submission code          # the exact built code (do not let the teammate rebuild it: the manifest records the files it loaded)
tar czf /tmp/models.tar.gz  -C submission models        # the real gate (purpose: ship), ~0.27 GB
tar czhf /tmp/devset.tar.gz -C submission devset        # 377 dev frames in the kit's format (never the 123 held-out frames); `h`: devset holds symlinks, store the files
docker save team0000:preprocess-x86 -o /tmp/team0000_preprocess_x86.tar       # ~10.4 GB, the image the lead declares; the digest below must match on both machines
tar -xOf /tmp/team0000_preprocess_x86.tar manifest.json | python3 -c "import json,sys; m=json.load(sys.stdin)[0]; print(m['RepoTags'], m['Config'])" | tee /tmp/IMAGE_DIGEST.txt
sha256sum /tmp/code.tar.gz /tmp/models.tar.gz /tmp/devset.tar.gz /tmp/team0000_preprocess_x86.tar \
          ~/INTER_IIT/interiit15.0/data/reference-2/268234921/BAND.tif ~/INTER_IIT/interiit15.0/data/reference-2/268234931/BAND.tif > /tmp/SHA256SUMS
```
Upload the packs, the image tar, `IMAGE_DIGEST.txt` and `SHA256SUMS` to the private Drive folder. Send the teammate: the Drive link, the reference-2 source link (the two pan scenes), the kit link, and the git commit of the repository branch to use.

## 1. Prerequisites (check first)
| Item | Needed | Check |
|---|---|---|
| OS | Linux x86_64 | `uname -m` -> `x86_64` |
| Driver | **>= 560** (e.g. 595.xx), GPU >= 8 GB | `nvidia-smi` |
| Docker | Engine >= 24 | `docker version` |
| NVIDIA Container Toolkit | registered with Docker | `docker info \| grep -i runtimes` lists `nvidia` (else `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`) |
| Python | 3.8+ with PyYAML (the kit scripts use only the standard library; the checker also reads `config.yaml`) | `python3 --version`; `python3 -c 'import yaml'` (else `pip install --user pyyaml`) |
| Disk | **>= 70 GB free** (the loaded image 10.4 GB + its tar 10.4 GB, scenes 23.5 GB, preprocess scratch ~25 GB, output ~4.6 GB; delete the tar after `docker load` to save 10 GB) | `df -h /var/lib/docker .` |

## 2. Get the files
```
mkdir -p ~/work && cd ~/work
git clone -b prep/pan-x86-teammate <the team repository URL> repo
cd repo
```
- **Kit:** download from the organisers' Drive (the team link), unpack so the folder is `~/work/repo/team_kit/` (contains `base/`, `harness/`, ...). It is git-ignored; never commit or re-share it.
- **Packs:** download `code.tar.gz`, `models.tar.gz`, `devset.tar.gz`, `SHA256SUMS` from the lead's private Drive folder into `~/work/dl/`.
- **Pan scenes:** from the reference-2 source: `268234921/BAND.tif` (scene A) and `268234931/BAND.tif` (scene B), 11.75 GB each, into `~/work/dl/`.
```
cd ~/work/dl && sha256sum -c SHA256SUMS           # paths of the two scenes in SHA256SUMS are the lead's: check those two by hand against the list
mkdir -p ~/work/repo/submission && cd ~/work/repo/submission
tar xzf ~/work/dl/code.tar.gz && tar xzf ~/work/dl/models.tar.gz && tar xzf ~/work/dl/devset.tar.gz
mkdir -p map_pan && cp ~/work/dl/268234921_BAND.tif map_pan/scene_a.tif && cp ~/work/dl/268234931_BAND.tif map_pan/scene_b.tif   # adjust the source names; cp, not symlinks
cat code/BUILD_INFO.json                           # the commit the lead built from
```

## 3. Load the lead's image (about 5 min, no network)
```
cd ~/work/dl
cat IMAGE_DIGEST.txt                                   # RepoTags ['team0000:preprocess-x86'] and the digest sha256:...
sha256sum -c SHA256SUMS 2>&1 | grep team0000_preprocess_x86      # OK (checked already in section 2 if you ran the whole list)
docker load -i team0000_preprocess_x86.tar
docker image ls team0000:preprocess-x86
docker save team0000:preprocess-x86 | tar -xO manifest.json | python3 -c "import json,sys; m=json.load(sys.stdin)[0]; print(m['RepoTags'], m['Config'])"      # must print the SAME line as IMAGE_DIGEST.txt
df -h / | tail -1
```
If the digest differs, stop and send both lines. Do not build the image yourself and do not retag another image under this name: the point of this run is that it is the lead's exact image.

## 4. Pre-flight: a REAL CUDA operation in the unmodified image, with the harness's flags (1 min)
`nvidia-smi` alone is not enough (it does not load the CUDA library).
```
docker run --rm --gpus all --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --entrypoint python3 team0000:preprocess-x86 -c \
 "import torch,tensorrt,numpy,sklearn,rasterio,cv2,pyproj,scipy,yaml; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), tensorrt.__version__, numpy.__version__, sklearn.__version__); x=torch.randn(1024,1024,device='cuda',dtype=torch.float16); print('matmul ok', bool((x@x).float().isfinite().all()))"
```
Expected: `2.8.0+cu126 True <your GPU> 10.3.0 1.26.4 1.7.2` and `matmul ok True`.
**If it fails** (for example `Error 804 forward compatibility` or `Error 803`): stop, send the full output and `nvidia-smi`. Do not modify the image.

## 5. Preprocess through the kit's harness, then serve 3 frames (about 30-60 min, GPU free)
```
cd ~/work/repo
mkdir -p submission/pan_final_preprocess runs
{ date; nvidia-smi --query-gpu=name,driver_version --format=csv; cat submission/code/BUILD_INFO.json; df -h / | tail -1; \
  python3 team_kit/harness/evaluate.py --image team0000:preprocess-x86 --code submission/code --models submission/models \
    --preprocess submission/pan_final_preprocess --run-preprocess --map submission/map_pan --dataset submission/devset --limit 3 --out runs/pan_final_3; } 2>&1 | tee runs/pan_final_preprocess.log
tail -n 5 submission/pan_final_preprocess/preprocess.log        # last line: PREPROCESS OK
```
Check the output (standard library only):
```
mkdir -p /tmp/pfroot && ln -sfn ~/work/repo/submission/pan_final_preprocess /tmp/pfroot/preprocess
python3 scripts/final_preprocess_check.py output /tmp/pfroot --code submission/code --models submission/models | tee runs/pan_final_check.txt      # must end: ALL CHECKS PASSED
```

## 6. All 377 dev frames on that output, in the unmodified image (about 20-40 min)
```
python3 team_kit/harness/evaluate.py --image team0000:preprocess-x86 --code submission/code --models submission/models \
    --preprocess submission/pan_final_preprocess --map submission/map_pan --dataset submission/devset --out runs/pan_final_377 2>&1 | tee runs/pan_final_377.log
cat runs/pan_final_377/score.json | head -30
grep -c "TRT FALLBACK" runs/pan_final_377/serve.stderr.log      # expect 0
```

## 7. Send back (to the lead's private Drive folder)
```
cd ~/work/repo
( cd submission/pan_final_preprocess && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > runs/pan_final_preprocess.sha256
{ date; uname -a; nvidia-smi; docker version; docker images --no-trunc | head -20; df -h .; free -g; } > runs/environment.txt 2>&1
tar czf pan_final_teammate.tar.gz --exclude='*.png' -C runs pan_final_preprocess.log pan_final_check.txt pan_final_preprocess.sha256 environment.txt pan_final_3 pan_final_377 pan_final_377.log
cp submission/pan_final_preprocess/preprocess.log runs/ 2>/dev/null; tar rzf pan_final_teammate.tar.gz -C runs preprocess.log 2>/dev/null || true
ls -l pan_final_teammate.tar.gz
```
Send `pan_final_teammate.tar.gz` (small: logs, hashes, results). **Do not send** the preprocess folder itself (4.6 GB) unless the lead asks for it.
The files under `submission/pan_final_preprocess` are owned by root (the container writes them); to delete them later:
`docker run --rm -v ~/work/repo/submission:/x --entrypoint sh team0000:preprocess-x86 -c 'rm -rf /x/pan_final_preprocess'`.

## 8. What the lead does with it
- `pan_final_check.txt` = ALL CHECKS PASSED, and `preprocess.log` lists scene_a and scene_b: the unmodified image runs our preprocess through the kit's harness.
- Compare `runs/pan_final_377/results.csv` with the lead's laptop run of the SAME final code and models on the same 377 frames (the lead keeps it; the older `e2e_final` used the previous query transform Tungsten and is not a reference any more): `.venv/bin/python scripts/final_preprocess_check.py serve <unpacked>/pan_final_377 <the lead's results folder> --max-m 5`.
  Different GPU, so a feature can differ by one float16 step; the answers should be the same or nearly (the organisers do not require byte-identical preprocess output).
- `pan_final_preprocess.sha256` against the laptop's output: expected NOT byte-identical across GPUs; it documents how much differs.

## 9. If something fails
| Symptom | Action |
|---|---|
| `could not select device driver "" with capabilities: [[gpu]]` | register the toolkit: `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `docker load` fails or the digest differs | send the output of `docker version`, `docker info \| head -30` and both digest lines |
| pre-flight fails (Error 804 / 803, `is_available()` False) | stop; send the output and `nvidia-smi` |
| `no space left on device` | delete `~/work/dl/team0000_preprocess_x86.tar` after the load, `docker builder prune -f`, free space, re-run the same command |
| `PREPROCESS OK` missing | send `runs/pan_final_preprocess.log` and `submission/pan_final_preprocess/preprocess.log` |
| score far from the lead's (about 50/60 on pan) | send the tarball; do not re-run with other settings |
