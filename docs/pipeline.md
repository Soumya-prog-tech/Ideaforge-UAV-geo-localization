# UAV Visual Geo-Localisation — Pipeline Design

Inter IIT Tech Meet 15.0 · ideaForge high-prep problem statement

This document fixes **what we use at every step and why**, in simple terms, with the papers, datasets and resources behind each choice. Each step will be explored in depth separately; this file is the map.

Tags used below:
- **Use** — the default choice we build first.
- **Fallback** — what we switch to if the default fails or is too slow.
- **Try later** — an experiment for after the baseline works.

---

## 0. The problem in one paragraph

Each test image (half EO/daytime, half IR/thermal) comes with an approximate location within 5 km, plus altitude, attitude and camera parameters. We must output the latitude/longitude of the **image centre** on a ~100 × 100 km satellite map, or say "no match". Scoring: < 100 m = +8, 100–250 m = +4, 250–500 m = +2, > 500 m = −4, no match = 0, with minimum answer rates per group and total runtime also scored. Everything runs on a **Jetson Orin NX 16 GB**. The map is released 24–48 h early, and we may preprocess it automatically on one GPU.

**Three facts shape the whole design:**
1. The 5 km prior plus metadata turns a "search the world" problem into "slide a picture around a small, known-scale map".
2. Accuracy better than 100 m earns nothing extra; the real danger is answers more than 500 m off.
3. The map is known in advance, so all heavy work moves offline.

---

## 1. Pipeline at a glance

```
OFFLINE (24–48 h before evaluation, 1 GPU, fully automatic)
  O1  Prepare map          reproject to metres, build multi-resolution pyramid
  O2  Adapt models         fine-tune on synthetic queries cut from this map (EO + synthetic IR)
  O3  Encode map           dense feature grid of the whole region
  O4  Multi-scale          one feature grid per altitude band
  O5  Localizability map   where on this map can a match be trusted?
  O6  Store                chunked files on NVMe + manifest

ONLINE (per image, on the Jetson)
  1  Normalize    warp image to top-down, north-up, map resolution
  2  Crop         load map features within ~5 km of the prior
  3  Coarse       slide query features over the map → heatmap → top-K candidates
  4  Verify       keypoint matching + RANSAC homography at each candidate
  5  Confidence   combine signals → calibrated probability of being right
  6  Decide       answer only if expected score > 0 (respecting availability floors)
```

### Decision summary

| Step | Use | Fallback | Try later |
|---|---|---|---|
| O1 Map prep | GDAL/rasterio reprojection to UTM, image pyramid | — | — |
| O2 Adaptation | Synthetic queries + symmetric InfoNCE + nearby hard negatives (Sample4Geo, Game4Loc, CAEVL); synthetic IR from ThermalGen | Skip adaptation, use pretrained weights | Self-supervised clustering (DMNIL) |
| O3 Map features | DINOv2 ViT-S/14 fine-tuned, same encoder family for map and query | Off-the-shelf DINOv2 | DINOv3-SAT teacher → distilled student (MobileGeo recipe) |
| O4 Multi-scale | 3 pyramid levels picked by altitude, search ±1 level | — | Learned scale estimation |
| O5 Localizability | Self-test pipeline on synthetic queries across the map | Peak-ratio self-similarity only | Learned matchability predictor |
| O6 Storage | Chunked arrays (Zarr / NumPy memmap) on NVMe | — | — |
| 1 Normalize | Ground-plane homography from intrinsics + attitude + altitude | — | DEM-based orthorectification (if allowed) |
| 2 Crop | Window = prior ± (5 km + footprint) | — | — |
| 3 Coarse | FFT correlation of dense features → top-K peaks | Global retrieval (Sample4Geo-style) | Learned heatmap head (OS-FPI) |
| 4 Verify (EO) | SuperPoint + LightGlue + MAGSAC++ | EfficientLoFTR | XFeat fast path |
| 4 Verify (IR) | MINIMA-trained SuperPoint + LightGlue + MAGSAC++ | XoFTR | STHN deep homography second opinion |
| 5 Confidence | Hand-built features → gradient-boosted trees → isotonic calibration per group | Logistic regression | UASTHN CropTTA as extra feature |
| 6 Decide | Expected-score rule (answer if P(correct) > 1/3) + availability floors | — | — |

_Measured so far (thermal_quick, 466 images, [FINE.md](FINE.md)): off-the-shelf SuperPoint+LightGlue verifies 16 % of the images, LoFTR 45 %, MINIMA-LoFTR (the cross-modal checkpoint) 66 %. MINIMA-LoFTR is the working choice; XoFTR and MINIMA-RoMa are not wired ([MATCHERS.md](MATCHERS.md))._

---

## 2. Offline steps

### O1 — Prepare the map

**Goal (simple):** turn the supplied satellite imagery into one clean map where every pixel is a known number of metres and can be looked up by coordinates.

**Use**
- Reproject the map to UTM, a projection measured in metres where distances are simple, using GDAL / rasterio.
- Build a pyramid: the same map at several resolutions (e.g. 1 m, 4 m and 16 m per pixel; exact values fixed after the organisers publish the map resolution and altitude bands).
- Cut overlapping tiles with a coordinate → tile index.

**Why:** later steps compare a rescaled UAV image with the map. That is only possible if the map's metres-per-pixel is known and uniform.

**Output:** map pyramid + tile index.

**References**
- Game4Loc / GTA-UAV (AAAI 2025): multi-level tiles and partial-overlap labelling — github.com/Yux1angJi/GTA-UAV
- Tools: GDAL, rasterio, pyproj

---

### O2 — Adapt models to this region

**Goal (simple):** before the test, teach our models what this particular region looks like, using only the map we were given.

**Use — synthetic query generator**
1. Cut random patches from the map at sizes matching footprints from ~100 m to several km.
2. Make them look like real UAV images:
   - small perspective warps (simulated camera tilt and metadata error);
   - small rotation and scale jitter;
   - blur, noise, vignetting, exposure changes;
   - colour and season shifts.
3. For the IR branch, convert patches to **synthetic thermal** with ThermalGen.
4. We cut the patch ourselves, so we know exactly where it came from: a free, correctly labelled training example.

**Use — training recipe**
- **Loss:** symmetric InfoNCE (Sample4Geo), with positives weighted by how much the query and map patch overlap (Game4Loc).
- **Hard negatives:** other patches **from within 5 km** of the true location, because at test time the model only has to choose between nearby places. After a first round, also add the patches the model currently confuses (Sample4Geo's Dynamic Similarity Sampling).
- **Fixed budget:** a pre-tested number of GPU hours and hyper-parameters, so nothing needs tuning after the map is released.
- **Safety check:** if adapted weights do worse on held-out synthetic queries than the base weights, keep the base weights.

**Fallback:** skip adaptation and use the weights trained on public datasets.

**Try later:** DMNIL-style clustering objective if synthetic-pair training plateaus.

**Why:** our evaluation region is unseen. Adapting to it is allowed as long as it is automatic and uses only organiser imagery. CAEVL (WACV 2026) shows training on satellite imagery alone, with good augmentations, is competitive with training on real UAV pairs.

**Output:** region-adapted EO and IR query encoders (and map encoder).

**References**
- Sample4Geo (ICCV 2023) — symmetric InfoNCE, GPS and similarity hard negatives — github.com/Skyy93/Sample4Geo
- Game4Loc (AAAI 2025) — overlap-weighted InfoNCE — github.com/Yux1angJi/GTA-UAV
- CAEVL / Beyond Paired Data (WACV 2026) — satellite-only self-supervised training — arxiv.org/abs/2512.02737
- ThermalGen (NeurIPS 2025) — RGB → thermal translation — github.com/arplaboratory/ThermalGen
- DMNIL (preprint 2025) — github.com/ISChenawei/DMNIL
- PAUL (preprint 2025) — training with noisy pairs — arxiv.org/abs/2508.20066

---

### O3 — Encode the map (dense feature grid)

**Goal (simple):** run a neural network over the whole map once and save a small "fingerprint" vector for every map cell (e.g. every 16 m × 16 m). Onboard, we only need to compute fingerprints for the query image.

**Use**
- **Encoder:** DINOv2 ViT-S/14, fine-tuned in O2. Small enough to run on the Jetson for the query side.
- **One map grid, two query encoders:** the map is EO, so it is encoded once. The EO query encoder and the IR query encoder are both trained to produce fingerprints in the **same space** as the map grid (the STGL approach for thermal queries).
- Fingerprints are L2-normalised and stored as FP16.

**Fallback:** off-the-shelf DINOv2 features (no fine-tuning). AnyLoc shows these already beat street-view-trained models on aerial imagery.

**Try later**
- **Asymmetric encoders:** a big satellite-pretrained teacher (DINOv3-SAT ViT-L) encodes the map offline; a small student is distilled to produce matching fingerprints onboard (MobileGeo recipe).
- **Thermal-rendered map:** use ThermalGen to make a thermal-looking copy of the map, encode it, and match IR queries thermal-to-thermal.

**Storage estimate:** 100 × 100 km at 16 m cells ≈ 39 M cells × 256 values × 2 bytes ≈ 20 GB. This fits on the 512 GB NVMe, not in RAM.

**References**
- DINOv2 — github.com/facebookresearch/dinov2
- DINOv3 incl. SAT-493M satellite model — github.com/facebookresearch/dinov3
- AnyLoc — foundation features for aerial VPR — github.com/AnyLoc/AnyLoc
- STGL (IROS 2023) — thermal query encoder against satellite map — github.com/arplaboratory/satellite-thermal-geo-localization
- MobileGeo (preprint 2025) — distillation for edge — github.com/SkyEyeLoc/MobileGeo

---

### O4 — Multi-scale versions

**Goal (simple):** a photo from 100 m and one from 3000 m cover very different ground areas, so keep map fingerprints at a few zoom levels and use the one that fits.

**Use**
- Build the O3 grid at ~3 cell sizes (e.g. 4–8 m, 16 m, 32 m).
- At query time, compute the footprint from altitude and FOV, then pick the level where the query becomes a few tens of cells across.
- Also try the neighbouring level (±1) in case altitude is slightly off.

**Why:** we know the altitude, so scale can be fixed by arithmetic instead of learned. The Altitude-Adaptive VPR paper shows scale normalisation is the main lever, and it does not even have true altitude.

**References**
- Altitude-Adaptive Vision-Only Geo-Localization (preprint 2026) — arxiv.org/abs/2602.23872
- UAV-VisLoc — 400–2000 m test data for checking scale handling

---

### O5 — Localizability map

**Goal (simple):** find out in advance which parts of this map are easy to localise on (road junctions, rivers, villages) and which are hard (uniform fields, forest, repetitive patterns).

**Use**
- Run our own online pipeline on thousands of synthetic queries spread across the map (from O2).
- For each map cell, record the success rate, correlation peak ratio and spread of top candidates.
- Save this as a low-resolution "trust map", used as an input to the confidence model in step 5.

**Fallback:** self-similarity only. Correlate each map patch with its own 5 km neighbourhood; a strong second peak means ambiguous.

**Why:** a generic predictor cannot know this region; measuring our own pipeline on it is exact. The same synthetic queries become our calibration data.

**References**
- SUE (CVPR 2024) — spread of top matches as an ambiguity measure — github.com/MubarizZaffar/SUE
- CMBP (GitHub project) — predicting localisation success from the map — github.com/ts42a/CMBP-For-UAV-localization
- Suitable-matching area selection (Remote Sensing 2024), RSPNet (Remote Sensing 2023) — matchability maps

---

### O6 — Store on NVMe

**Goal (simple):** save everything so the Jetson can quickly load just the part of the map it needs.

**Use**
- Chunked arrays (Zarr or NumPy memmap), chunk size ~1–2 km.
- Keep raw map tiles too (step 4 needs pixels).
- A manifest recording model versions, scales, coordinate system and checksums, for reproducibility.

**Tools:** Zarr, NumPy, rasterio.

---

## 3. Online steps (per image, on the Jetson)

### Step 1 — Normalize the image

**Goal (simple):** make the UAV photo look like a piece of the satellite map: viewed from straight above, north at the top, same metres-per-pixel.

**Use**
1. Undistort with the given camera parameters.
2. Build the **ground-plane homography** from intrinsics `K`, attitude (roll, pitch, yaw → rotation `R`) and height `h`:
   `x ~ K · [r1  r2  t] · (X, Y, 1)ᵀ`
   Inverting it warps the image onto the ground.
3. Rescale to the chosen pyramid level (nadir resolution ≈ `h / f_px` metres per pixel).
4. Compute the **output point**: project the image-centre ray to the ground. For a tilted camera this is not the point under the UAV.
5. **IR only:** contrast stretch (percentile clipping or CLAHE). Optionally add an edge/gradient channel, since structure survives the thermal–visible gap better than brightness.

**Why:** this removes scale and rotation differences for free, so later steps only search for position.

**Try later:** DEM-based orthorectification for hilly areas, if a DEM is supplied or allowed.

**References**
- FPCV lectures: Image Formation, Camera Calibration, Image Stitching (homography, RANSAC, warping) — fpcv.cs.columbia.edu
- Kinnari et al. (RA-L 2022) — matching orthoprojected UAV images — github.com/aalto-intelligent-robotics/sivl
- OrthoLoC (Sep 2025) — UAV images vs orthophotos + DSM; AdHoP homography preconditioning
- CM-Bench (preprint 2026) — thermal preprocessing comparison — arxiv.org/abs/2603.12690

---

### Step 2 — Crop the search window

**Goal (simple):** load only the part of the map that could contain the answer.

**Use**
- Window = prior location ± (5 km + half the footprint + margin).
- Read those chunks from NVMe (~200 MB at 16 m cells, a fraction of a second).

> **Implemented:** `coarse.search.region: prior_disc` (this window) or `whole_map` (the whole
> grid; on the small evaluation maps the clipped prior disc leaks the truth location, so
> whole-map search is the unbiased reference). Large windows are correlated in tiles. See
> [COARSE.md](COARSE.md) "Search region".

---

### Step 3 — Coarse localization

> **Implemented:** see [COARSE.md](COARSE.md). Per-image level (`level_mode: adaptive`; thermal
> 4 / 8 / 16 m), direct conv2d correlation (not FFT yet), rotation search `coarse.rotation`
> (±28° in 4° steps for UAV-VisLoc, whose heading error reaches ±30°; thermal experiments use
> ±4° in 2° steps, its heading error is ~1°), pushpull fill of the empty canvas area. The query
> encoder is still the EO DINOv2 (zero-shot on thermal); optional query self-centring
> (`coarse.query.center: self`, in progress) removes the common thermal direction that makes
> lakes and no-data win ([COARSE.md](COARSE.md) "Query centring"). Truth-rank diagnostics
> measure where the true place ranks among distinct places.

**Goal (simple):** slide the query's fingerprint map over the window's fingerprint map and find where it fits best.

**Use**
1. Encode the normalised query with the EO or IR query encoder → small fingerprint grid.
2. Compare it with the map at every position (cosine similarity), using **FFT-based correlation** so the whole window is scored at once → a **heatmap**.
3. Repeat for a few rotations (±5–10°) and the neighbouring scale level, to absorb metadata error.
4. Keep the **top-K peaks** (K ≈ 5) that are far apart (non-maximum suppression).
5. Record the **peak ratio** (best ÷ second-best) and the **spread** of the top peaks, both used for confidence.

**Fallback:** global retrieval — one vector per image compared to map tiles (Sample4Geo / BoQ style). Simpler, but less precise and no heatmap.

**Try later:** a learned heatmap head (OS-FPI) instead of plain correlation.

**Why:** with known scale and rotation, correlation needs no tile grid, gives a heatmap directly, and costs one small network pass plus an FFT.

**References**
- AnyLoc — dense DINOv2 features for aerial data
- OS-FPI (IEEE JSTARS 2024) — heatmap localisation of a UAV image on a satellite map — github.com/cjhing/OS-FPI
- SUE (CVPR 2024) — spread of top-K as uncertainty
- Sample4Geo, BoQ — retrieval fallback
- FPCV lectures: Template Matching, Fourier Transform, Convolution Theorem

---

### Step 4 — Verify each candidate

**Goal (simple):** zoom in on each candidate and check with independent, detailed evidence whether the image really fits there, then refine the position.

**Use — EO**
- SuperPoint keypoints + LightGlue matching between the normalised query and the map tile.
- MAGSAC++ to fit a homography and count inliers.

**Use — IR**
- SuperPoint + **MINIMA-trained LightGlue** (trained to match across visible and thermal).
- MAGSAC++ as above.

**Checks for both**
- **Tile scale:** query and map tile share one GSD, fixed (`verify.gsd_m`) or per image
  (`verify.gsd_mode: adaptive`: query tile ~`target_px` wide, never finer than the map raster
  nor upsampling the photo more than `max_upsample`). Map margin = max(`margin_min_m`,
  `margin_cells` × coarse cell).
- **Sanity check:** after normalisation, the correct homography is almost a pure shift. Big rotation, scale or shear means a false match.
- **Refine:** map the image centre through the homography to get the final position.
- **Early exit:** if the first candidate verifies strongly, skip the rest to save time.

**Fallback:** EfficientLoFTR (EO) and XoFTR (IR), both better on low texture but slower.

**Try later**
- XFeat as a very fast first pass on easy EO images.
- STHN deep homography as a second opinion for IR.

**Why:** coarse correlation can be fooled by look-alike areas; keypoint geometry is independent evidence and gives inlier counts, the strongest confidence signal.

**References**
- SuperPoint — github.com/magicleap/SuperPointPretrainedNetwork
- LightGlue (ICCV 2023) — github.com/cvg/LightGlue
- MINIMA (CVPR 2025) — github.com/LSXI7/MINIMA
- XoFTR (CVPRW 2024) — github.com/OnderT/XoFTR
- EfficientLoFTR (CVPR 2024) — github.com/zju3dv/EfficientLoFTR
- XFeat (CVPR 2024) — github.com/verlab/accelerated_features
- STHN (RA-L 2024) — github.com/arplaboratory/STHN
- MAGSAC++ — OpenCV `cv2.USAC_MAGSAC`
- CM-Bench (preprint 2026) — independent ranking of matchers on visible–IR
- SCC-Loc (preprint 2026) — outlier filtering and multi-candidate consensus ideas — github.com/FloralHercules/SCC-Loc

---

### Step 5 — Confidence

**Goal (simple):** estimate the **probability that our answer is right**, so we can decide whether to answer.

**Use — signals we collect**
- Coarse: best peak score, peak ratio, spread of top-K peaks.
- Verify: inlier count, inlier ratio, reprojection error, how far the homography is from a pure shift.
- Agreement: distance between coarse and refined positions; do several candidates agree?
- Context: localizability value at the answer (O5), altitude band, EO vs IR, image sharpness/contrast.

**Use — model**
- A small gradient-boosted tree model (LightGBM) predicting P(error < 100 m) and P(error > 500 m).
- **Isotonic calibration** so that "0.7" really means right 70% of the time.
- **Separate calibration per group** (EO/IR × altitude band).
- Trained on held-out real data (public datasets, later organiser data) plus synthetic queries from O2/O5; check how much synthetic-trained calibration drifts on real images.

**Fallback:** logistic regression on the same signals.

**Try later:** UASTHN-style CropTTA — run verification on a few crops and use the spread of answers as an extra signal.

**Why:** with a −4 penalty, the confidence model is worth as much as the matcher. The research shows simple signals (spread of top matches, inlier counts) beat learned uncertainty networks.

**References**
- SUE (CVPR 2024) — github.com/MubarizZaffar/SUE
- To Match or Not to Match (CVPRW 2025) — inlier count as reliability — github.com/FarInHeight/To-Match-or-Not-to-Match
- UASTHN (ICRA 2025) — CropTTA — github.com/arplaboratory/UASTHN
- Isotonic regression (Zadrozny & Elkan 2002), temperature scaling (Guo et al. 2017)
- Tools: scikit-learn (`IsotonicRegression`, reliability diagrams), LightGBM

---

### Step 6 — Decide and write output

**Goal (simple):** answer only when answering is expected to earn points.

**Use**
1. Expected score of answering:
   `E = 8·P(<100) + 4·P(100–250) + 2·P(250–500) − 4·P(>500)`
   Answer if `E > 0`, otherwise return `no match`. With only "right" and "badly wrong" outcomes, this means **answer if P(right) > 1/3**.
2. **Availability floors:** if a group answers too rarely, lower its threshold and answer its most confident images until the floor is met.
3. Write one row per image: `name, status, latitude, longitude, confidence`, converting UTM back to WGS84.
4. Scoring weights and floors live in a config file, since final values arrive in Week 1.

**References**
- Selective classification (Geifman & El-Yaniv, NeurIPS 2017)

---

## 4. Training before the competition

| Stage | What | Data |
|---|---|---|
| A. Zero-training baseline | Off-the-shelf DINOv2 + SuperPoint/LightGlue, full pipeline, measure score | UAV-VisLoc (EO), Boson-nighttime (IR) |
| B. EO encoder | Train EO query/map encoder (InfoNCE + overlap weighting + nearby hard negatives) | UAV-VisLoc, GTA-UAV, OrthoLoC, UAV-GeoLoc |
| C. IR encoder | Train IR query encoder against EO map features | Boson-nighttime, ThermalGen sets, Thermal-UAV / Thermal-UAV-Paired, synthetic thermal from ThermalGen |
| D. Matchers | Pick EO/IR matcher on held-out data; optional fine-tune | Same as B/C; CM-Bench rankings as a guide |
| E. Region-adaptation recipe | Test O2 on held-out regions as if each were the unseen test region | Leave-region-out splits of the above |
| F. Calibrator | Train and calibrate step-5 model per group | Held-out real queries + synthetic queries |

Organiser training data (end of Week 2) replaces or extends these at every stage.

**Rule:** always evaluate on regions the model never saw in training (leave-region-out), because the final evaluation region is unseen.

---

## 5. Evaluation

Judge every change by the **competition score**, per group (EO/IR × altitude band):
- score under the published table;
- answer rate (availability);
- error distribution (median, % within 100 / 250 / 500 m);
- calibration (reliability diagram);
- latency per image and in total, **measured on the Jetson Orin NX**.

---

## 6. Deployment

- Docker image on the organiser-specified JetPack base.
- Export networks to ONNX → TensorRT FP16; fixed input sizes per altitude band.
- Peak memory well under 16 GB (shared CPU/GPU); map features read per window, never loaded whole.
- No network access at runtime; all weights inside the image.
- Declare all pretrained models and licences in the technical report.

---

## 7. Datasets

| Dataset | Modality | Altitude / scene | Use | Link |
|---|---|---|---|---|
| UAV-VisLoc | EO | 400–2000 m, multi-terrain, China | Legacy EO benchmark (queries are now IR only) | github.com/IntelliSensing/UAV-VisLoc · HF mirror `mvidem/UAV-VisLoc` |
| OrthoLoC | EO | UAV vs orthophoto + DSM, 47 regions (DE/US), 6-DoF poses | Normalisation and verification testing | OrthoLoC paper (Dhaouadi et al., 2025) |
| UAV-GeoLoc | EO | Top-down UAV → satellite patch | EO pretraining (nadir queries) | hf.co/datasets/RingoWRW97/UAV-GeoLoc |
| GTA-UAV | EO (synthetic) | Multi-altitude, partial overlap | EO pretraining with overlap weighting | hf.co/datasets/Yux1ang/GTA-UAV-LR |
| Aerial Image Matching Benchmark | EO | UAV images + position, orientation, altitude metadata | Testing normalisation with real metadata | ieee-dataport.org/documents/aerial-image-matching-benchmark-dataset |
| VPAIR | EO | 300–400 m, Germany | Extra EO evaluation | github.com/AerVisLoc/vpair |
| AnyVisLoc | EO | 30–300 m, oblique | Low-altitude band testing | github.com/UAV-AVL/Benchmark |
| Boson-nighttime | IR (night) ↔ EO satellite | Mostly desert | IR pretraining, first IR baseline | hf.co/datasets/xjh19972/boson-nighttime |
| ThermalGen datasets | IR (day + night) ↔ EO | DJI-day, Bosonplus day/night | Daytime IR + training the RGB→thermal generator | hf.co/datasets/xjh19972/ThermalGen-Dataset (gated) |
| Thermal-UAV | IR (day + night) ↔ EO + DSM | Urban + rural, ~300 m AGL, Changsha | **The primary benchmark dataset** (`configs/datasets/thermal_uav.yaml`) | hf.co/datasets/FloralHercules/Thermal-UAV |
| Thermal-UAV-Paired | IR ↔ EO | Paired | IR evaluation | github.com/YuxinWang879/SAMF |
| HIT-UAV | IR only | High-altitude infrared | Real thermal appearance for checking synthetic IR | hf.co/datasets/Kiuyha/hit-uav-thermal-human-detection |
| Caltech Aerial RGB-T | EO + IR pairs | Natural terrain | RGB→thermal translation training | github.com/aerorobotics/caltech-aerial-rgbt-dataset |

---

## 8. Learning resources

| Topic | Resource |
|---|---|
| Camera geometry, homography, RANSAC, template matching, Fourier | First Principles of Computer Vision (Shree Nayar) — fpcv.cs.columbia.edu: Image Formation; Camera Calibration; Image Stitching; Image Processing I–II; Edge Detection; Optical Flow |
| Attention / transformers | The Illustrated Transformer — jalammar.github.io/illustrated-transformer |
| Contrastive learning (InfoNCE) | Lilian Weng, "Contrastive Representation Learning" — lilianweng.github.io |
| Visual place recognition | Schubert et al., "Visual Place Recognition: A Tutorial" — arxiv.org/abs/2303.03281 |
| Matchers | LoFTR project page — zju3dv.github.io/loftr; LightGlue paper — arxiv.org/abs/2306.13643 |
| Kalman / probability intuition | "How a Kalman filter works, in pictures" — bzarg.com |

## 9. Libraries and tools

| Purpose | Tool |
|---|---|
| Geospatial I/O and projections | GDAL, rasterio, pyproj |
| Geometry, homography, RANSAC | OpenCV (MAGSAC++), Kornia |
| Deep learning | PyTorch; Hugging Face Transformers (EfficientLoFTR) |
| Matchers | LightGlue, MINIMA, XoFTR repos |
| Feature storage | Zarr, NumPy memmap |
| Calibration and confidence | scikit-learn, LightGBM |
| Edge deployment | ONNX, TensorRT, Docker on JetPack |

---

## 10. Open questions for the organisers (Discord)

1. Is the target the **image-centre ground point** or the **UAV position**?
2. Resolution and source of the reference imagery?
3. Is a DEM supplied, or may one be used?
4. Does attitude include heading, and how accurate is the metadata?
5. Is "IR" thermal (LWIR/MWIR) or near-infrared, and which camera?
6. Are images independent frames or flight sequences?
7. Exact scoring weights per group, availability floors and latency formula.

---

## 11. Main references

| # | Paper | Venue | Link |
|---|---|---|---|
| 1 | Sample4Geo | ICCV 2023 | arxiv.org/abs/2303.11851 |
| 2 | Game4Loc / GTA-UAV | AAAI 2025 | arxiv.org/abs/2409.16925 |
| 3 | CAEVL — Beyond Paired Data | WACV 2026 | arxiv.org/abs/2512.02737 |
| 4 | ThermalGen | NeurIPS 2025 | arxiv.org/abs/2509.24878 |
| 5 | STGL — Long-range UAV Thermal Geo-localization | IROS 2023 | arxiv.org/abs/2306.02994 |
| 6 | STHN | RA-L 2024 | arxiv.org/abs/2405.20470 |
| 7 | UASTHN | ICRA 2025 | arxiv.org/abs/2502.01035 |
| 8 | MINIMA | CVPR 2025 | arxiv.org/abs/2412.19412 |
| 9 | XoFTR | CVPRW 2024 | arxiv.org/abs/2404.09692 |
| 10 | CM-Bench (preprint) | 2026 | arxiv.org/abs/2603.12690 |
| 11 | LightGlue | ICCV 2023 | arxiv.org/abs/2306.13643 |
| 12 | EfficientLoFTR | CVPR 2024 | arxiv.org/abs/2403.04765 |
| 13 | XFeat | CVPR 2024 | arxiv.org/abs/2404.19174 |
| 14 | AnyLoc | RA-L 2024 | arxiv.org/abs/2308.00688 |
| 15 | MobileGeo (preprint) | 2025 | arxiv.org/abs/2510.22582 |
| 16 | OS-FPI | IEEE JSTARS 2024 | github.com/cjhing/OS-FPI |
| 17 | SUE | CVPR 2024 | arxiv.org/abs/2404.00546 |
| 18 | To Match or Not to Match | CVPRW 2025 | arxiv.org/abs/2504.06116 |
| 19 | Altitude-Adaptive VPR (preprint) | 2026 | arxiv.org/abs/2602.23872 |
| 20 | Kinnari — Season-invariant localization | RA-L 2022 | arxiv.org/abs/2110.01967 |
| 21 | SCC-Loc + Thermal-UAV (preprint) | 2026 | arxiv.org/abs/2604.03120 |
| 22 | UAV-VisLoc | 2024 | arxiv.org/abs/2405.11936 |

Full list with advantages and disadvantages: "UAV Geo-Localisation – Research Paper Tracker" Google Sheet.
