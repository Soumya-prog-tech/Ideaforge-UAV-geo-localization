# SpectraDINO-T: a thermal query encoder for the frozen DINOv2 map space

Plain-language guide plus the exact commands. Code: `geoloc/train/spectradino/`. Idea credit: PR #20
(`spectradino`, teammate's fork), after the SpectraDINO paper (arXiv 2605.02258); none of its code is reused.

## 1. What it is, and why the map side stays frozen

The stored map features come from the frozen DINOv2 ViT-S/14-reg looking at satellite **RGB** (`features.model`,
final-layer patch tokens, PCA 384 to 128 per map). A thermal photo shown to the same network gives features that
are not quite in the same place: the network never saw thermal images. The student is a copy of that ViT with a
1-channel input and small LoRA adapters, trained so that **a thermal patch produces the token the frozen teacher
produces for the RGB patch at the same place**. Training pairs are IR-500K (RGB + IR of the same scene).

The map side must not change. The features are stored on disk for 100 x 100 km and cost hours to recompute; any
change in the map encoder would also invalidate every cached experiment. So only the **query encoder** is swapped.
The student takes the grey photo, returns 384-d tokens, and everything after it stays exactly as it is: the map
store's PCA, L2 norm, **self-centring**, the correlation search, CropTTA, the gate and the fine stage.

**Interaction with self-centring** (`coarse.query.center: self`, `geoloc.coarse.query.center_cells`): per query
canvas, after PCA and L2 norm, the mean of the valid cells is subtracted and the cells are re-normalised; the map is
not centred. Centring removes the direction every cell of a thermal photo shares (its "tint"). A student trained to
match the RGB teacher may already remove part of that tint, so centring may help less; or it may be as useful as
before. Experiments EXP-046 (with centring) and EXP-047 (without) measure it. The validation reports patch re-ID
both on raw and on centred features for the same reason. An optional loss (`loss.ccos_weight`, default 0) trains the
student directly for the centred match: `1 - cos(centre(student), teacher)`.

## 2. The model (`model.py`)

* **Teacher** = `Dinov2Encoder` of the map side: `dinov2_vits14_reg`, same weights file, final block after the norm,
  patch tokens only (CLS and the 4 registers dropped), ImageNet mean/std, fp16 on CUDA. Frozen, eval, no grad.
* **Student** = a second copy of the same ViT with
  * a 1-channel patch embedding. It takes the grey image in [0, 1]; the ImageNet normalisation is folded into its
    weights (`fold_patch_embed`: `W' = sum_c W_c / std_c`, bias adjusted by the means), which is the "sum of the RGB
    weights" initialisation done exactly. At step 0 `student(grey) == teacher(grey x 3)` (max abs diff about 2e-5, a
    test prints it), so step 0 is the current baseline;
  * LoRA (own implementation) on `qkv`, `fc1`, `fc2` of all 12 blocks, rank 16 by default (about 1.1 M trainable of
    22.9 M parameters); optionally the last N blocks fully trainable (`lora.unfreeze_last`).
* `merge_and_export` folds LoRA into the weights and saves a plain 1-channel ViT state dict (`student_merged.pt`);
  `load_merged` needs no LoRA code. `export.py` writes a fixed-size ONNX (batch axis dynamic) and checks it against
  PyTorch (434 px: max abs diff 4e-5). The run-time position-embedding resize is baked in as a constant (ONNX cannot
  express DINOv2's antialiased bicubic resize); only standard ops.
* Query path: `coarse.encoder.query: spectradino` + `coarse.encoder.query_ckpt`. Thermal-UAV images are grey in 3
  identical channels, so the encoder takes channel 0. Masked-token modes (`fill: attnmask`) are not supported (use
  `pushpull`, the default).

## 3. Data (`data.py`)

IR-500K pairs: `rgb/`, `ir/` (same stems), `manifest.csv`. 3 % of every source is held out by a stem hash (`val`,
never trained on). Per-source sampling weights (aerial x2, LLVIP x1, FLIR/MSRS x0.5); the counts and the effective
share are printed at start-up.

* Geometry, identical for both images of a pair: rotation 0-360 deg, scale 0.6-1.4, flips, random window.
* Crop size drawn per batch from 224 / 336 / 434 (multiples of 14; 434 = 31 patches = the real 8 m query canvas);
  non-square allowed; capped to the largest multiple of 14 that fits the smallest image of the batch.
* Photometric, IR only, before the geometry: random percentile stretch, gamma, gain/bias, blur, noise (mimicking
  per-frame gain and contrast differences between cameras; DJI JPEGs are already per-frame stretched 8-bit),
  optional polarity inversion (`data.invert_p`, default 0).
* Rotation padding is filled with `geoloc.coarse.query.fill_empty(..., "pushpull")`, the function that fills the
  query canvas; patches that are mostly padding (`query_cell_valid`, >= 0.5 real pixels, the pipeline's rule) are
  excluded from the loss and from validation.
* `data.teacher_context`: `crop` (default) the teacher sees the same crop; `full` the teacher sees a 518 px window
  (the map tile size) that contains the crop at a patch-aligned offset and the loss uses its tokens under the crop.
  The first is simpler, the second is closer to how the map was encoded (518 px tiles, four views per cell). The
  choice is logged and stored in the checkpoint and in `student_merged.pt`. With `full`, `L_cls` is skipped.

## 4. Losses (`losses.py`), all on L2-normalised patch tokens in the 384-d teacher space (before PCA)

`L = L_cos + 0.5 L_nce + 0.1 L_cls (+ ccos_weight x L_ccos)`.
`L_cos`: 1 - cosine to the teacher patch at the same place. `L_nce`: patch InfoNCE, positive = same place;
negatives = the other valid teacher patches of the image plus 256 random ones from other images (keeps patches
distinguishable; EXP-025 showed that losing distinctiveness hurts). `L_cls`: global token. Each term is logged.

## 5. Validation (every `train.val_every` steps; `val_metrics.csv`)

On the held-out IR-500K split, at crops 224 and 434 px: the loss terms, and **patch re-identification** per source:
for every IR patch the nearest teacher-RGB patch in the same image: top-1 (exact place) and within one patch, on raw
and on centred student features (the teacher is never centred). The same numbers for the **untrained baseline**
(the IR image, replicated to 3 channels, through the frozen teacher) are written once at the start (`model =
baseline`), so every number has a reference. Re-ID is computed in 384-d (no PCA: the PCA belongs to one map).

## 6. Commands, in order (you run them; nothing here uploads by itself)

Local, before training:

```bash
# alignment check of the IR-500K pairs (20 pairs per source; overlays + median shift per source)
uv run python scripts/spectradino_alignment.py --root /path/to/ir500k --out outputs/spectradino/alignment
# smoke tests (CPU, tiny fake dataset: 2 steps, checkpoint, resume, 2 more steps, validation, export)
uv run pytest tests/test_spectradino_*.py -q
# GPU smoke test on the laptop, 50 steps on a fake dataset (about 1 min)
uv run python -m geoloc.train.spectradino.fake --out outputs/spectradino/fake_ir500k --per-source 40 --size 640 512
uv run python -m geoloc.train.spectradino.train --config configs/spectradino_t.yaml --run-dir outputs/spectradino/smoke_gpu \
    --set data.root=outputs/spectradino/fake_ir500k data.val_frac=0.1 train.max_steps=50 train.val_every=25 val.max_images=60
```

Kaggle (the IR-500K dataset is yours; the rest is below):

```bash
# 1. build the code bundle (geoloc without viz + 2 configs + pinned requirements; no data, no credentials/)
bash scripts/kaggle/build_code_bundle.sh
#    edit dist/kaggle_code/dataset-metadata.json: your Kaggle username in "id"
# 2. upload it as a (private) dataset
kaggle datasets create -p dist/kaggle_code            # later: kaggle datasets version -p dist/kaggle_code -m "msg"
# 3. manual: create a PRIVATE model repo on huggingface.co (e.g. <you>/spectradino-t-ckpt), create a token that can
#    write to that repo only, and add it to Kaggle as a Secret named HF_TOKEN (the kernel page: Add-ons > Secrets,
#    attach it to this kernel). Never put the token in a file in this repo.
# 4. edit kaggle/spectradino_train/kernel-metadata.json (username, the two dataset slugs) and HF_REPO in run.py, then
kaggle kernels push -p kaggle/spectradino_train
kaggle kernels status <you>/spectradino-t-train
# 5. when the session ends (or at any time): the run folder (logs, val_metrics.csv, student_merged.pt)
kaggle kernels output <you>/spectradino-t-train -p outputs/spectradino/kaggle_out
```

Resume in a new session: push the kernel again (`kaggle kernels push -p kaggle/spectradino_train`). `run.py` passes
`--resume auto`, which takes the newest `ckpt_step########.pt` among the run folder and the HF repo and continues
(optimiser, scaler, step and RNG states restored; the sample stream is re-seeded from the step). A session ends
cleanly 10 minutes before `--time-budget-h 11.5` with a final checkpoint (uploaded) and `student_merged.pt`.
Checkpoints go to the HF repo every 20 minutes (the newest 2 are kept there and locally).
Set `train.max_steps` from the measured speed: the cosine schedule ends at `max_steps`; the time budget only cuts a run.
Do a first Kaggle run with `EXTRA_SET = ["train.max_steps=20"]` in `run.py` to check the install and the data paths.

Pull the result to the laptop:

```bash
# from the kernel output, if the run finished: outputs/spectradino/kaggle_out/run/student_merged.pt
# or from a checkpoint in the HF repo (e.g. a run that was cut):
huggingface-cli download <you>/spectradino-t-ckpt ckpt_step00030000.pt --local-dir outputs/spectradino/ckpt
uv run python scripts/export_spectradino_merged.py outputs/spectradino/ckpt/ckpt_step00030000.pt \
    --out weights/spectradino_t/student_merged.pt
# optional: ONNX (fixed size) and the timing next to the old encoder
uv run python scripts/export_spectradino_onnx.py weights/spectradino_t/student_merged.pt --height 434 --width 434
uv run python scripts/time_query_encoder.py --ckpt weights/spectradino_t/student_merged.pt --canvas 434 --rotations 5
```

## 7. Test on Thermal-UAV (coarse only, after a checkpoint exists)

### 7.0 Step-0 integration check (done 2026-10-29, passes)

The untrained student (`SpectraDinoStudent` at step 0, merged and saved) must give the DINOv2 baseline through the real
benchmark path, which checks the wiring (grey channel, normalisation folded into the stem, token layout, PCA, centring,
search) before a trained file is judged. Same coarse config twice on `thermal_smoke` (10 frames, fft backend), once with
`coarse.encoder.query: dinov2`, once with the step-0 file:

```bash
uv run python -c "import yaml; from geoloc.train.spectradino.model import SpectraDinoStudent, merge_and_export; \
  merge_and_export(SpectraDinoStudent(yaml.safe_load(open('configs/default.yaml'))['features']['model']), 'outputs/spectradino/step0/student_merged.pt')"
uv run python scripts/benchmark.py --name step0_dino    --override <dino.yaml>    --set thermal_smoke --stages coarse --no-results-row
uv run python scripts/benchmark.py --name step0_student --override <student.yaml> --set thermal_smoke --stages coarse --no-results-row
uv run python scripts/compare_runs.py step0_dino step0_student --dataset thermal_uav --set thermal_smoke
```

Result: R@1, R@10, truth rank identical in every group; the top-1 cell equal on 10 of 10 frames; all 100 candidate
positions equal as sets; candidate scores differ by at most 2.7e-4 (fp16 noise).

```bash
# EXP-046: SpectraDINO-T + centring, compared with EXP-006;  EXP-047: no centring, compared with EXP-005
uv run python scripts/benchmark.py --exp EXP-046 --set thermal_quick
uv run python scripts/benchmark.py --exp EXP-047 --set thermal_quick
```

Both read `coarse.encoder.query_ckpt: weights/spectradino_t/student_merged.pt`. Their reports (R@1, R@10, truth rank,
band shares, paired cluster bootstrap over `sub_flight`) are written by the benchmark into
`docs/experiments/EXP-046_*.md` / `EXP-047_*.md`. The stage cache key follows the **content** of the student file.
If EXP-046 beats EXP-006, the full pipeline (best fine config of EXP-023) on `thermal_quick` against EXP-023 comes
next; the gate was trained on DINOv2 coarse scores, so it must be retrained out-of-fold for the new encoder, and the
notes must say so. Never the locked test set without `--confirm-test` and an OK.

### 7.1 Diagnosis of EXP-046 (2026-10-29): why the student loses to DINOv2 with centring

All on thermal_quick (466 frames), coarse only, fft backend, paired per frame.

| Test | DINOv2 | SpectraDINO-T | Reading |
|---|---|---|---|
| R@1 < 100 m, 128-d (EXP-006+fft / EXP-046) | 77.5 % | 61.2 % | student worse by 16 points |
| R@1 < 100 m, 384-d, no PCA | 71.5 % | 61.2 % | PCA is not what hurts the student; 384-d even hurts DINOv2 |
| Variance of the query tokens inside the map PCA subspace (50 frames) | 79 % | 88 % | the PCA keeps MORE of the student's variance |
| Mean cosine at the truth minus at random placements | 0.158 | 0.158 | the true place is matched equally well |
| Spread of the random placements' scores (`heat_std`, median) | 0.027 | 0.039 | the student's score map is rougher |
| Share of placements scoring above the truth (mean) | 0.5 % | 1.8 % | more look-alike places beat the truth |
| Effective dimension of the token covariance | 11.1 | 9.3 | the student uses fewer directions |

Commands: `uv run python scripts/feature_check.py --n 50 --run dinov2=outputs/benchmark/EXP-006+fft/thermal_quick
--run student=outputs/benchmark/EXP-046/thermal_quick` and `uv run python scripts/fill_feature_columns.py <run folders>`
(fills `feat_cos_*` of finished runs from their `per_image.parquet`, no re-run).

Checkpoint curve (only the newest two checkpoints are kept on the HF repo, so older steps may not exist):

```bash
uv run --with huggingface_hub python -c "from huggingface_hub import list_repo_files as l; print(l('soumyajhunjhunwala/spectradino-t-ckpt'))"
mkdir -p outputs/spectradino/ckpt weights/spectradino_t/steps
for N in 00001000 00005000 00011000 00022000; do          # whichever of these exist
  uv run --with huggingface_hub huggingface-cli download soumyajhunjhunwala/spectradino-t-ckpt ckpt_step$N.pt --local-dir outputs/spectradino/ckpt
  uv run python scripts/export_spectradino_merged.py outputs/spectradino/ckpt/ckpt_step$N.pt --out weights/spectradino_t/steps/student_step$((10#$N)).pt
  uv run python scripts/benchmark.py --from EXP-046 --set thermal_quick -c coarse.encoder.query_ckpt=weights/spectradino_t/steps/student_step$((10#$N)).pt
done
uv run python scripts/checkpoint_curve.py --val-csv <val_metrics.csv from the Kaggle output> --steps 1000 5000 11000 22000 --final EXP-046:<its step>
```

## 8. Known limits

* The teacher target for a 224 px crop has less context than the 518 px map tiles (four-view averaging). That is why
  `teacher_context: full` exists; the first run uses `crop`.
* IR-500K is mostly street-level and surveillance imagery besides the aerial sources; the source weights bias the
  draw towards aerial. Thermal-UAV is a different camera, altitude and season: this is a transfer test.
* fp16 AMP on T4/P100 (no bf16). The Kaggle requirements are pinned to the versions tested locally; the first Kaggle
  run is a 20-step check. `huggingface-hub` is not installed locally: the sync code is tested against a stub API.
* A later stage may fine-tune on Thermal-UAV pairs; it is not built here, and no Thermal-UAV data is used for training.
