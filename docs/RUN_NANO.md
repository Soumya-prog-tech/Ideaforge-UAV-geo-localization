# Orin Nano (JetPack 6.2.2, arm64, 8 GB) test bundle: commands in order

Everything is relative to this folder (`~/nano_bundle`). Nothing here is the final 15 W Orin NX measurement: the Nano is a smoke test of the
arm64 image, the TensorRT path and the harness, so every harness run uses `--any-power-mode`. Do not copy this folder anywhere public (organiser material).

What is in it
- `kit/` the organisers' kit files needed on the device (harness, tools, interface, base scripts, starter). `base/` the published base image tar.
- `team/` the team image's build context (`Dockerfile`, `requirements.txt`, `gpu_check.py`, `.dockerignore`), `code/` (the shipped default: XoFTR as fp32 TensorRT, `verify.engine: trt_fp32`) and `code_fp16/` (the same code, only `verify.engine: trt` = fp16 XoFTR engines; section 9), `models/` (**TEST-ONLY gate**, see `models/TEST_ONLY_GATE.txt`: fitted on Thermal-UAV
  with scikit-learn 1.7.2 before the final serve settings (TensorRT XoFTR, early exit) exist; the shipped gate will be refitted on those features), `preprocess_old/` (output of `code/preprocess` on the old RGB ideaforge map), `preprocess_pan/` (the same for the two reference-2 pan scenes; only if present, see `MANIFEST.txt`).
  Both preprocess folders were made on the x86 laptop (torch fp16 features). The serve start-up on the Nano builds its own TensorRT engine for the query encoder.
- `data/dataset/` the 377 **development** frames in the kit's format (never the held-out frames), `data/map_old/` the old map GeoTIFF, `data/map_pan/` only a stand-in note:
  `serve` never reads `/data/map` (everything it needs is in `preprocess/`), the harness only mounts the folder, so the 23.5 GB of scenes are not copied.

## 0. Checks (nothing is changed)
```
cat /etc/nv_tegra_release                       # R36, REVISION 4.x or later (JetPack 6.1+ / 6.2.x)
docker version --format '{{.Server.Version}}'; docker buildx version
docker info | grep -i runtimes                  # must list nvidia
sudo nvpmodel -q                                # the NX target is mode 2 (15 W); the Nano has its own modes: only note the number
df -h /var/lib/docker .                         # >= 40 GB free
free -g; swapon --show
python3 --version                               # the kit scripts need 3.8+, standard library only
```

## 1. Base image
```
cd ~/nano_bundle
sha256sum base/uav-geoloc-base_jp6-arm64-001.tar.gz        # 81efc39a80360761b8df4de842352a63953ba75ed164a1584afa8bef1086117f
docker load -i base/uav-geoloc-base_jp6-arm64-001.tar.gz
python3 kit/tools/freeze.py --check-base                   # must say the base is the published one
docker run --rm --runtime nvidia --entrypoint python3 uav-geoloc-base:jp6-arm64 /opt/base/first_boot_check.py     # CUDA, cuDNN, TensorRT, nvcc: all must pass
```

## 2. Team image (needs the network once: Jetson wheel index, apt, pip)
```
cd ~/nano_bundle/kit/base
./build.sh starter-arm64 --context ../../team --tag uavloc:nano
docker run --rm --runtime nvidia -v ~/nano_bundle/team/gpu_check.py:/gpu_check.py --entrypoint python3 uavloc:nano /gpu_check.py
docker run --rm --runtime nvidia --entrypoint python3 uavloc:nano -c "import torch,numpy,sklearn,cv2,rasterio,pyproj,scipy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, sklearn.__version__)"
```
Expected last line: `2.8.0 True 1.26.4 1.7.2`. Torch `False` = stop and send the output.

## 3. Harness on the kit's sample set (protocol test)
```
cd ~/nano_bundle/kit
python3 harness/make_sample_data.py ../sample/
python3 harness/evaluate.py --image uavloc:nano --code ../team/code --models ../team/models \
    --map ../sample/map --dataset ../sample/dataset --out ../runs/sample --any-power-mode
```
(No `--preprocess`: every answer is `no_match`; this tests READY, stdout discipline and the loop.)

## 4. Dev frames, old RGB map: 20 images, then all 377
```
python3 harness/evaluate.py --image uavloc:nano --code ../team/code --models ../team/models --preprocess ../team/preprocess_old \
    --map ../data/map_old --dataset ../data/dataset --limit 20 --shuffle 1 --out ../runs/old20 --any-power-mode
python3 harness/evaluate.py --image uavloc:nano --code ../team/code --models ../team/models --preprocess ../team/preprocess_old \
    --map ../data/map_old --dataset ../data/dataset --out ../runs/old377 --any-power-mode
```
Laptop reference for the same frames and map (torch fp16 query encoder): about 92.9 points of 60-scale accuracy, answer rate about 96 %, about 3 s per image.

## 5. Dev frames, pan maps (only if `team/preprocess_pan` exists)
```
python3 harness/evaluate.py --image uavloc:nano --code ../team/code --models ../team/models --preprocess ../team/preprocess_pan \
    --map ../data/map_pan --dataset ../data/dataset --limit 20 --shuffle 1 --out ../runs/pan20 --any-power-mode
python3 harness/evaluate.py --image uavloc:nano --code ../team/code --models ../team/models --preprocess ../team/preprocess_pan \
    --map ../data/map_pan --dataset ../data/dataset --out ../runs/pan377 --any-power-mode
```
Laptop reference: pan B about 83.7, answer rate about 85 %.

## 6. What to bring back
```
cd ~/nano_bundle
for r in sample old20 old377 pan20 pan377; do [ -d runs/$r ] && tar czf runs_$r.tar.gz --exclude='*.png' -C runs $r; done
{ date; cat /etc/nv_tegra_release; sudo nvpmodel -q; docker version; docker images --no-trunc | head; df -h .; free -g; } > environment.txt 2>&1
```
Bring: `runs_*.tar.gz` (results.csv, score.json, timing.csv, runtime_profile.csv, serve.stderr.log, summary.json), `environment.txt`, and the output of steps 0-2.
Look first at `serve.stderr.log`: the line `engine: ...` (TensorRT engine built or torch fallback), `forbidden modules imported`, any `SLOW(` / `HARD TIMEOUT`, and `timing.csv` for images above 25 s.

## 7. TensorRT XoFTR, CFOG and the 29 s deadline policy: what to measure (NX 16 GB 15 W simulation, pan map)
Apply the same power / clock limits your teammate used for the simulation BEFORE each run (`sudo nvpmodel -q` goes into `environment.txt`), keep `--any-power-mode`, and use the
pan map. Run the 377 frames once with TensorRT (the shipped setting) and, for the comparison, once with PyTorch XoFTR: `cp -r team/code team/code_torch` and in
`team/code_torch/config.yaml` change the line `  engine: trt` that sits under `verify:` (the last section of the file) to `  engine: torch`, e.g.
`awk '/^verify:/{v=1} v&&/^  engine: trt/{sub("trt","torch")} 1' team/code/config.yaml > team/code_torch/config.yaml`; run it with `--code ../team/code_torch --out ../runs/pan377_torch`.
```
cd ~/nano_bundle/kit
sudo tegrastats --interval 1000 --logfile ../runs/pan377/tegrastats.log &  TS=$!            # peak memory (RAM is shared with the GPU on a Jetson)
python3 harness/evaluate.py --image uavloc:nano --code ../team/code --models ../team/models --preprocess ../team/preprocess_pan \
    --map ../data/map_pan --dataset ../data/dataset --out ../runs/pan377 --any-power-mode
sudo kill $TS
# per-stage seconds (median / p90 / max), candidates, early exits, PyTorch fallbacks, frames over 25 s / 29 s, and the harness-clock overhead:
docker run --rm -v ~/nano_bundle/runs:/runs -v ~/nano_bundle/team_tools:/t uavloc:nano python3 /t/stage_table.py /runs/pan377/serve.stderr.log \
    --timing /runs/pan377/timing.csv --json /runs/pan377/stages.json
```
1. **Start-up** (engine builds; must stay well inside 10 minutes): `grep -E "encoder:|matcher:|locator ready|warm-up" ../runs/pan377/serve.stderr.log`. Each XoFTR part logs `building the TensorRT engine ...` and
   `engine ready after N s` (or `TensorRT unavailable ... this part runs in PyTorch`); the line `engines: done in N s; MemAvailable ...` is the total build time of all four engines (they are built FIRST, before any model or the feature store is loaded; a child that fails is retried once after gc + empty_cache, and every build logs MemAvailable before and after: a `the retry worked` line means the first attempt ran out of memory). Send these lines.
2. **Per stage and per frame**: the `stage_table.py` output above (`total`, `decode`, `coarse`, `cfog`, `verify`, `v_normalize`, `v_map_read`, `v_match`, `v_pnp`, `gate`), frames over 25 s.
3. **Deadlines**: `grep DEADLINE ../runs/pan377/serve.stderr.log` (one line per image where the soft or hard stop fired) and `grep -c "SLOW(" ...`.
4. **Overhead against the harness clock**: printed by `stage_table.py --timing` ("harness seconds minus internal total": median, max).
5. **Peak memory**: `grep -o 'RAM [0-9]*/[0-9]*MB' ../runs/pan377/tegrastats.log | sed 's/RAM //; s/\/.*//' | sort -n | tail -1` (MB).
6. **Accuracy**: `cat ../runs/pan377/score.json`; laptop reference F2 83.7 without CFOG (pan B).
Bring `runs/pan377/{score.json,summary.json,timing.csv,stages.json,serve.stderr.log,tegrastats.log}` for both settings.


## 8. Timing caches, dedicated CUDA stream, per-candidate log, adaptive polarity (2026-11-07)
**Timing caches (start-up build time).** The start-up reads `models/trt_timing.cache` (DINOv2) and `models/trt_timing_xoftr.cache` (XoFTR, all three parts) when they exist
("timing cache: read <name>" in the log; "none" otherwise). They must be made ON THE TARGET DEVICE (a cache from another GPU or TensorRT version is ignored, not an error). Once, on the Nano
at MAXN_SUPER, in the same container as the real run, with a writable folder mounted for the output:
```bash
rm -rf "${TMPDIR:-/tmp}/trt"                                    # no engines left over: they must be built
mkdir -p /out/caches
UAVLOC_TIMING_CACHE_OUT=/out/caches code/run serve < /dev/null  # builds the engines, writes the caches, exits when stdin closes
ls -l /out/caches                                               # trt_timing.cache  trt_timing_xoftr.cache
```
(`docker run -e UAVLOC_TIMING_CACHE_OUT=/out/caches -v <host folder>:/out ...` with the usual mounts.) Ship them by rebuilding the models folder:
`scripts/build_models.py ... --timing-cache /out/caches/trt_timing.cache --xoftr-timing-cache /out/caches/trt_timing_xoftr.cache`. A second start-up must then log "timing cache: read ...";
compare the "ready after" times of the two start-ups. (An alternative that skips the build altogether: prebuilt plans in `models/engines/`, key = ONNX hash + TensorRT version + GPU name, used as they are if the key matches.)

**Dedicated CUDA stream.** `determinism.configure_torch` now switches the serve process to a dedicated torch stream before any engine is created, so every TensorRT `execute_async_v3`
(DINOv2 and the three XoFTR parts use `torch.cuda.current_stream()`) runs on it; the "Using default stream in enqueueV3()" warning must be gone (log line `determinism: {'cuda_stream': 'dedicated', ...}`).

**Per-candidate log.** Every image writes one `STAGES` line (stderr). A candidate is `c2=trt/52/1/2.10/a=n:41:0:0.85,i:52:1:1.20/q=296x296/m=544x544`:
engine / inliers / verified / seconds, then every matcher call in the order tried (`n` normal or `i` inverted query tile : inliers : verified : seconds), the query tile and the map tile in pixels.
At the end of the line: `rss` (this process), `swap` (its pages in swap), `avail` (system MemAvailable), `gpu` (peak torch allocation), all MiB. `scripts/stage_table.py` prints the memory maxima
and the full STAGES line of every image over 25 s ("SLOW ..."), which says whether a slow frame had many candidates, both polarities, a large tile, a PyTorch fallback, or swap.

**Adaptive polarity** (`verify.polarity: adaptive`, shipped default since 2026-11-09 (user decision; section 16 of SUBMISSION_PLAN had measured `both` 0.22 points higher)): the polarity the coarse search found a candidate with is matched first and the other
polarity only if it did not verify; about half the matcher calls of `both`. The answer differs from `both` only when both polarities verify and the second would have had more inliers.
Compare with `scripts/make_variant_root.py --set verify.polarity=adaptive` (docs/RUN_TRT_CFOG.md step 3).


## 9. fp32 vs fp16 on the Nano, pan map, nvpmodel mode 3 (NX 15 W simulation) (2026-11-07)
Decided on the laptop (pan map, 377 frames, CFOG on): TensorRT fp32 (TF32 on) beats PyTorch; fp16 is 0.22 points (of 60) lower and 23 % faster, but fp16 engines are not reproducible across builds,
so the fp32/fp16 choice is made on these Nano timings. Two code folders, identical except `verify.engine` (`make_nano_bundle.sh` checks it): `team/code` = fp32, `team/code_fp16` = fp16.
All harness runs keep `--any-power-mode`. Pan map only. Everything below is run from `~/nano_bundle/kit`.

**9.0 Power mode** (before everything, once per boot; the number goes into `environment.txt`)
```
cd ~/nano_bundle/kit
sudo nvpmodel -m 3 && sudo nvpmodel -q                     # must print the mode 3 name and "3"
sudo nvpmodel -q > ../environment_mode.txt; date >> ../environment_mode.txt
```
Do not run `jetson_clocks` unless your teammate's simulation did; the harness records whether clocks are locked.

**9.1 Helpers** (paste once per shell)
```
cd ~/nano_bundle/kit
run_pan () {      # run_pan <team/ code folder> <runs/ name> [extra harness args]: one container, fresh /tmp, engines built at start-up
  local code=$1 out=$2; shift 2
  mkdir -p ../runs/$out
  sudo tegrastats --interval 1000 --logfile ../runs/$out/tegrastats.log & local TS=$!
  python3 harness/evaluate.py --image uavloc:nano --code ../team/$code --models ../team/models --preprocess ../team/preprocess_pan \
      --map ../data/map_pan --dataset ../data/dataset --out ../runs/$out --any-power-mode "$@" 2>&1 | tee ../runs/$out.log
  sudo kill $TS
}
same_results () { # same_results <run a> <run b>: the RESULT lines the serve process printed (serve.stdout.log) must be identical byte for byte
  local a=../runs/$1 b=../runs/$2 t; t=$(mktemp -d)
  grep '^RESULT' $a/serve.stdout.log > $t/a; grep '^RESULT' $b/serve.stdout.log > $t/b
  echo "$1 vs $2: $(wc -l < $t/a) / $(wc -l < $t/b) RESULT lines, sha256 $(sha256sum < $t/a | cut -c1-12) / $(sha256sum < $t/b | cut -c1-12)"
  if cmp -s $t/a $t/b && [ -s $t/a ]; then echo "  RESULT lines IDENTICAL"; else echo "  RESULT lines DIFFER:"; diff $t/a $t/b | head -20; fi
  # the engines themselves: the start-up cosines (TensorRT vs PyTorch, 5 decimals) of both starts
  diff <(grep -oE 'cosine( mean)? [0-9.]+( min [0-9.]+)?' $a/serve.stderr.log) <(grep -oE 'cosine( mean)? [0-9.]+( min [0-9.]+)?' $b/serve.stderr.log) > /dev/null && echo "  start-up cosines identical" || echo "  start-up cosines DIFFER"
}
```

**9.2 Timing caches, once, on this device, in mode 3.** The caches make two builds pick the same kernel tactics, which is what the reproducibility check below tests. Both variants write into one folder
(each start-up reads what the earlier one wrote), so the XoFTR cache holds the fp32 and the fp16 tactics.
```
cd ~/nano_bundle
mkdir -p caches empty_dataset runs
for V in code code_fp16; do
  docker run --rm -i --runtime nvidia --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g \
    -e UAVLOC_TIMING_CACHE_OUT=/out -v $PWD/caches:/out \
    -v $PWD/data/map_pan:/data/map:ro -v $PWD/team/$V:/data/code:ro -v $PWD/team/models:/data/models:ro \
    -v $PWD/team/preprocess_pan:/data/preprocess:ro -v $PWD/empty_dataset:/data/dataset:ro \
    --entrypoint /data/code/run uavloc:nano serve < /dev/null 2> runs/cache_$V.log
  grep -E "encoder:|matcher:|locator ready" runs/cache_$V.log | cut -c1-200
done
ls -l caches                                                      # trt_timing.cache  trt_timing_xoftr.cache  (both non-empty)
cp caches/trt_timing.cache caches/trt_timing_xoftr.cache team/models/     # every run below reads them from models/ (read-only there)
sha256sum team/models/trt_timing*.cache > runs/caches.sha256; cat runs/caches.sha256
```
Stop here if a variant's log has `TensorRT unavailable` or `FALLBACK`, or `ls` shows a missing cache, and send `runs/cache_*.log`.

**9.3 The first 20 pan frames, each variant, built twice (reproducibility + timing).** Four runs, each its own container (fresh `/tmp`, so the engines are built again from the same cache), the same 20 frames
(`--shuffle 1 --limit 20` as in section 5: the same fixed random 20 every time):
```
cd ~/nano_bundle/kit
run_pan code       pan20_fp32_a --shuffle 1 --limit 20
run_pan code       pan20_fp32_b --shuffle 1 --limit 20
run_pan code_fp16  pan20_fp16_a --shuffle 1 --limit 20
run_pan code_fp16  pan20_fp16_b --shuffle 1 --limit 20
same_results pan20_fp32_a pan20_fp32_b
same_results pan20_fp16_a pan20_fp16_b
```
`IDENTICAL` for both = the engines built from the shipped cache give the same answers in every container. A DIFFER for fp16 only is the expected failure (fp16 stays a non-default); a DIFFER for fp32 is a bug to report.
Timing of the 20 frames: `cat ../runs/pan20_*/summary.json` (or `stage_table.py` as in section 7).

**9.4 All 377 pan frames, fp32 (the default).**
```
cd ~/nano_bundle/kit
run_pan code pan377_fp32
docker run --rm -v ~/nano_bundle/runs:/runs -v ~/nano_bundle/team_tools:/t uavloc:nano python3 /t/stage_table.py /runs/pan377_fp32/serve.stderr.log \
    --timing /runs/pan377_fp32/timing.csv --json /runs/pan377_fp32/stages.json
grep -o 'RAM [0-9]*/[0-9]*MB' ../runs/pan377_fp32/tegrastats.log | sed 's/RAM //; s/\/.*//' | sort -n | tail -1       # peak RAM, MB
```

**9.5 All 377 pan frames, fp16: only if fp32 p90 > 20 s or any DEADLINE line.** The rule runs itself:
```
cd ~/nano_bundle/kit
cat > ../runs/gate_fp16.py <<'PY'
import csv, sys
d = sys.argv[1]
t = sorted(float(r["seconds"]) for r in csv.DictReader(open(f"{d}/timing.csv")))
p90 = t[int(round(0.9 * (len(t) - 1)))]
dl = sum("DEADLINE" in ln for ln in open(f"{d}/serve.stderr.log", errors="replace"))
print(f"fp32: {len(t)} frames, p90 {p90:.2f} s, max {t[-1]:.2f} s, DEADLINE lines {dl}")
sys.exit(0 if (p90 > 20 or dl) else 1)
PY
if python3 ../runs/gate_fp16.py ../runs/pan377_fp32; then
  echo "fp32 too slow or deadline hit: running fp16 on all 377"
  run_pan code_fp16 pan377_fp16
  docker run --rm -v ~/nano_bundle/runs:/runs -v ~/nano_bundle/team_tools:/t uavloc:nano python3 /t/stage_table.py /runs/pan377_fp16/serve.stderr.log \
      --timing /runs/pan377_fp16/timing.csv --json /runs/pan377_fp16/stages.json
else
  echo "fp32 is fast enough (p90 <= 20 s, no DEADLINE): fp16 is not run on all 377"
fi
```

**9.6 Deadline margin (SPEC section 3.5: 30 s from the harness sending the row; GPU, about 5 min, after 9.4).** Two things to measure: (a) the harness seconds minus the server's own time of the same image (the pipe, the clock), from the
377-frame run; (b) how late the hard stop fires, `alarm_lag` of the `MARGIN` lines: Python runs the SIGALRM handler only between bytecodes, so the signal waits for the C / TensorRT call that is running. (b) needs timeouts, so a copy of the
code with the deadlines cut to 1.0 / 1.5 s (a measurement, never shipped) is run on 40 frames: the timer then fires inside every kind of call. The answers of that run are meaningless (mostly `no_match`).
```
cd ~/nano_bundle
rm -rf team/code_deadline && cp -r team/code team/code_deadline
sed -i 's/^SOFT_S = 29.0/SOFT_S = 1.0/; s/^HARD_S = 29.0/HARD_S = 1.5/' team/code_deadline/geoloc/serve/server.py
grep -n '^SOFT_S\|^HARD_S' team/code_deadline/geoloc/serve/server.py                 # SOFT_S = 1.0, HARD_S = 1.5
cd kit; run_pan code_deadline pan40_deadline --shuffle 1 --limit 40; cd ..
grep -c "alarm_lag" runs/pan40_deadline/serve.stderr.log                              # about 30-40: one per timed-out image
python3 team_tools/deadline_margin.py runs/pan377_fp32 --out runs/margin_377.json | tee runs/margin_377.txt          # harness minus server time, the answer-time distribution
python3 team_tools/deadline_margin.py runs/pan40_deadline runs/pan377_fp32 --target 29.5 --out runs/margin_deadline.json | tee runs/margin_deadline.txt    # alarm_lag + the proposal
```
`runs/margin_deadline.txt` ends with the proposal: HARD_S = 29.5 - overhead p99 - the largest measured alarm_lag - 0.25 s, SOFT_S = HARD_S - candidate p99 - finalize p99. Nothing is changed by it; the numbers go to the lead. The bring-back (9.7) takes `pan40_*` and `margin_*`.

**9.7 Bring back**
```
cd ~/nano_bundle
{ date; cat /etc/nv_tegra_release; sudo nvpmodel -q; docker version; docker images --no-trunc | head; df -h .; free -g; cat runs/caches.sha256; } > environment.txt 2>&1
cp environment.txt runs/
tar czf runs_step9.tar.gz --exclude='*.png' --exclude=stage -C runs $(cd runs && ls -d pan20_* pan377_* pan40_* margin_* cache_*.log caches.sha256 gate_fp16.py environment.txt)
ls -l runs_step9.tar.gz
```
What to look at first: `same_results` output (section 9.3), `summary.json` and `stages.json` per run (p90, max, frames over 25 s, DEADLINE), peak RAM, and `score.json` for fp32 against the laptop (pan fp32 50.90 of 60, 326 answered, 1 wrong).
