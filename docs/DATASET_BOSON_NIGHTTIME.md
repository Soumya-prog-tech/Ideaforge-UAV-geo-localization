# Boson-nighttime: dataset analysis (STEP 1, read-only)

Dataset: Hugging Face `xjh19972/boson-nighttime` (STGL / STHN papers). Everything below was measured on the local
files; nothing was written except this report and two figures in `outputs/notebooks/bn_analysis/`
(`sample_pairs.png`, `footprints.png`). Numbers marked *paper* come from the STGL / STHN papers and READMEs, not
from our own measurement.

## 0. What is actually on disk (read this first)

| Item | Finding |
|---|---|
| Version | **v1**, not v3. `data/boson_nighttime/satellite-thermal-dataset-v1/` holds the 4 tar.gz parts (74 GB, sizes equal the Hugging Face listing) and the 7 `.h5` files next to them are their extracted content. v3 (not downloaded) only adds STHN extras: unpaired satellite crops and *generated* (TGM) thermal images. The real thermal data is all in v1, so v1 is what we need. |
| Extra local data (**a different dataset**) | `data/thermalgen_dataset/maps/` is the separate, gated **ThermalGen** dataset (1.3 GB, its own terms), not part of `boson-nighttime` v1. It holds **the full Bing satellite map** `satellite/20201117_BingSatellite.png` and **the six full thermal flight mosaics** `Boson/boson_region1_flight{1..6}_night_*.png`, all in one pixel frame (23,744 x 9,088 px). The h5 crops are exact windows of these PNGs (section A). |
| Disk | `data/boson_nighttime` = 154 GB: 91 GB of h5 + 74 GB of tar.gz parts (redundant once the h5 are verified; not deleted). Three empty `*.incomplete` files in `.cache/huggingface` are harmless. |
| Python | `h5py` is not in the project venv; I used throwaway `uv run --no-project --with h5py ...` environments. Step 2 needs `h5py` added to `pyproject.toml` (or read the PNG mosaics instead). |

## A. Layout and format

```
data/boson_nighttime/
  train_queries.h5   5.8 GB   13,011 thermal crops      train_database.h5  6.1 GB   13,011 satellite crops
  val_queries.h5     5.8 GB   13,011                    val_database.h5    6.3 GB   13,011
  test_queries.h5   11.6 GB   26,568                    test_database.h5  13.3 GB   26,568
  extended_database.h5  42.1 GB   79,950 satellite crops (no thermal)
  satellite-thermal-dataset-v1/  README.md + thermal_dataset.tar.gz.part{aa,ab,ac,ad}   (the h5 above, packed)
  .cache/huggingface/            download bookkeeping only
```

Every h5 has the same three datasets (no attributes, no other keys), chunked one image per chunk, lzf-compressed:

| key | shape | dtype |
|---|---|---|
| `image_data` | (N, 512, 512, 3) | uint8 |
| `image_name` | (N,) | object (bytes) |
| `image_size` | (N, 2) | int64 (always [512, 512]; in `extended_database` it reads [1, 512], a harmless metadata slip) |

**Name encoding.** `image_name` = `@a@b`, e.g. `@2956@2056`, `@1006@1756`, `@4831@5311`, `@256@256`, `@8831@11596`.
- `a` = **row**, `b` = **column**, of the **crop centre**, in the pixel grid of the Bing map (0 = north / west edge).
  Proof: the satellite crop at `@a@b` equals `bing[a-256:a+256, b-256:b+256]` with mean |difference| **0.00** on 12 random
  crops from all four database files; reading it as (column, row) gives 6 to 35.
- It is a **pixel coordinate, not lat/lon and not UTM**. There is **no georeference anywhere in the dataset** (no CRS, no
  zone, no GeoTIFF, no lat/lon). `@256@256` is the first extended crop (centre 256 = half a crop from the edge), and
  `a` ≤ 8,831 / `b` ≤ 11,596 fit the 9,088 x 23,744 map.
- Query `i` and database `i` always have the **same name** (checked for train, val, test): same centre, same 512 x 512.
- No names are shared between train, val, test or extended.

**Licence / terms.** Nothing local. The v1 README only says how to un-tar and links the STGL repo. The Hugging Face
dataset card returned 401 (gated), so its terms are unknown to me. The STHN code is MIT (*paper/repo*). The ThermalGen
copy that holds the maps is gated "for non-commercial research and educational use only" and points to the Bing and
ESRI copyright terms. Keep all of it under `data/` (gitignored).

**STHN README** (read online, v3 text): dataset is "Boson-nighttime from STGL plus unpaired satellite images and
TGM-generated thermal images"; default window `W_S = 512` (`larger` = 1536); six flights, three (9 PM, 12 AM, 2 AM) over
the upper region and three (10 PM, 1 AM, 3 AM) over the lower region, the lower region split into train and val; a
generated-data fix in 2025/12 excludes the test region. It says nothing about GSD, stride or the name format.

## B. The thermal images

| split | rows in h5 | distinct positions | flights |
|---|---|---|---|
| train | 13,011 | **10,256** | 2 (4,992 rows), 4 (2,755), 6 (5,264) |
| val | 13,011 | 13,011 | 2 (4,992), 4 (2,755), 6 (5,264) |
| test | 26,568 | 26,568 | 1 (7,632), 3 (11,660), 5 (7,276) |
| extended | 79,950 | 79,950 | satellite only, no thermal |

(The paper's 10,256 / 13,011 / 26,568 are train distinct positions / val / test.) Each query file is stored as **three
blocks, one per thermal flight** (a block starts where the row coordinate jumps back). I identified the flight of each
block by matching crops against the six mosaics (mean |difference| **0.00** for all nine blocks): test = flights 1, 3, 5;
train and val = flights 2, 4, 6. Train rows 4,992..7,746 (flight 4) repeat the positions of flight 2 with a different
thermal image and the **same** satellite crop: that is why train has 2,755 duplicated names.

**Format.** 512 x 512, uint8 (8 bit), 3 channels. The channels are almost grey: G = B exactly, R differs from G on about
5 % of the pixels (by up to 36 grey levels), so treat the image as **single-channel (use G)**. Value range of 5 random
images per split (R channel; percentiles 1/5/50/95/99):

| split | min..max | mean | std | pct (1, 5, 50, 95, 99) |
|---|---|---|---|---|
| train | 75..232, 29..247, 0..255, 80..191, 59..205 | 106 to 130 | 6.6 to 29 | 85..198 |
| val | 69..203, 91..209, 18..185, 92..184, 82..153 | 116 to 132 | 7.0 to 14 | 92..161 |
| test | 0..169, 90..190, 30..220, 94..183, 99..162 | 118 to 134 | 7.0 to 16 | 100..186 |

Whole-mosaic grey levels (G, over data pixels): 1st to 99th percentile about 82 to 183 (flights 1, 3, 5: 95 to 159),
so the images are **low-contrast** (std 7 to 17 on the typical crop); the 0 and 255 extremes are no-data and
saturation. There is no radiometric (16-bit) information.

**Raw frames or mosaic crops? Mosaic crops.** Each thermal crop is `mosaic_k[a-256:a+256, b-256:b+256]`, an exact window
of one of the six flight PNGs, which are structure-from-motion orthomosaics registered to the Bing map (*paper*: SfM,
orthorectified against the satellite map at the same resolution). Consequences:
- **North-up, nadir, orthorectified**; no heading, roll, pitch or distortion.
- **No per-image metadata**: no altitude, attitude, heading, intrinsics, timestamp, GNSS. The h5 has only name, size, pixels.
- **No-data**: mosaic gaps are black (RGB = 0, alpha = 0; the two definitions agree). From the mosaics, the share of a
  crop that is data: train and val 100 % valid for all 26,022 rows; test 26,376 of 26,568 rows are at least 95 % valid
  and all are at least 80 % valid (192 rows with some black wedge). The sample montage shows one black seam line.
- Capture (*paper*): FLIR Boson 640, 8.7 mm lens, HFOV 50°, nadir, 9 PM to 4 AM, "approx. 1 m/px". The altitude is not
  stated; 640 px x 1 m over a 50° field of view implies roughly 690 m AGL (my arithmetic, not a stated value).

**GSD and footprint.** The map (23,744 x 9,088 px) is 215.78 km² if a pixel is exactly 1 m, which is the area the
STHN paper states for its augmented set, and the ThermalGen config uses the same extents in the same units. So
**GSD = 1.0 m/px nominal**; a 512 px crop covers **512 x 512 m** (0.26 km², diagonal 724 m). The true Bing pixel size
is not in the files, so metre errors are "map-pixel metres" and may be a few percent off.

**Overlap.** Crops are cut on a **35 px stride** (rows and columns, within a flight), so neighbours overlap by
1 - 35/512 = **93 %** in one direction. Each flight has its own lattice offset (phase) so crops from different flights do not
coincide but lie 5 to 25 px apart. In the test region 59 % of the covered ground is seen by all three flights, 20 % by two,
22 % by one; in train + val 60 % / 33 % / 7 %. The **same ground therefore appears up to 3 times, at different times of the night.**

## C. The satellite imagery

- **One map exists, but not inside the h5.** The h5 only has crops. The full map is
  `data/thermalgen_dataset/maps/satellite/20201117_BingSatellite.png`: RGB, 23,744 x 9,088 px (w x h), ~1 m/px,
  **215.8 km²**, no no-data. Source: Bing aerial (Maxar), file dated 2020-11-17 (*paper*: Bing RGB imagery). Each database crop is an exact window of it.
- The `extended_database` is a **complete 246 x 325 grid** (centres 256..8,831 by 35 and 256..11,596 by 35, no gaps)
  covering rows 0..9,087 and columns 0..11,851: the **left half of the map, 107.7 km²**. It could be stitched back, but the full map
  already exists, so there is no reason to reconstruct anything.
- Same-source alternative in the same frame: `20201117_ESRI_Satellite.png` (23,744 x 9,088, RGB). I did not check its alignment to the Bing map.
- **Pairing:** thermal crop and satellite crop share name, centre and size (512 x 512 px, same pixel grid). The thermal
  mosaics were registered to the Bing map by the authors; the registration error is not documented (see section E).
- Content: sandy dune desert with sparse structures and irrigated farm blocks. The thermal blocks lie in the empty-dune
  part; the farms, roads and canals are mostly south of row 5,100 (in the map, not in any thermal split).

## D. Regions and splits

All coordinates are (row a, column b) of the map; crop extents include the ±256 px half crop. 1 px ≈ 1 m.

| split | rows | cols | box (N-S x E-W km) | union of footprints | thermal crops |
|---|---|---|---|---|---|
| **test** (flights 1, 3, 5) | 270..2,707 | 1,400..9,397 | 2.44 x 8.00 | 19.4 km² | 26,568 |
| train (flights 2, 4, 6) | 2,650..5,087 | 1,800..5,637 | 2.44 x 3.84 | 9.3 km² | 13,011 |
| val (flights 2, 4, 6) | 2,650..5,087 | 5,575..9,487 | 2.44 x 3.91 | 9.5 km² | 13,011 |
| all thermal | | | | 37.7 km² | 52,590 |
| satellite map | 0..9,088 | 0..23,744 | 9.09 x 23.74 | 215.8 km² | |

Per-flight crop-grid extents (rows x cols, union area): flight 1: 750..2,487 x 1,500..9,397 (13.7 km²); flight 3:
270..2,672 x 1,500..9,397 (18.9); flight 5: 1,040..2,707 x 1,400..9,367 (13.3); flight 2: 2,700..4,997 x 1,800..9,487 (8.8 train + 8.8 val);
flight 4: 2,700..4,192 (5.7 + 5.7); flight 6: 2,650..5,087 (9.2 + 9.2). The paper's "33 km²" is a bit below my 37.7 km² union of crop footprints (different counting).

**Disjoint?** Yes as blocks: test lies 2.4 km **north** of train and val; train and val are **east-west neighbours** at the same
latitude. But the blocks touch, and the half-crop margins overlap: the footprints of **640 test rows (2.4 %)** intersect the train/val
footprints, and 133 train rows intersect val (141 val rows intersect train). A clean evaluation needs a buffer (section E).
Plot: `outputs/notebooks/bn_analysis/footprints.png` (top: crop-grid extents of every flight over the Bing map; bottom:
union footprints per split). `sample_pairs.png` shows nine thermal / satellite pairs (3 per split).

## E. What this means for our benchmark

### Prior
- A uniform 5 km prior disc has 78.5 km². The three thermal blocks are 19.4 km² (test) and 9.3 / 9.5 km² (train, val): **if the map were only the thermal region, the disc would cover all of it** and whole-map search would be the honest setting.
- **But the full 215.8 km² Bing map is available**, so a prior disc is meaningful. Measured on 300 random queries (prior drawn uniformly in a 5 km disc around the truth, search disc clipped to the map):

| queries | mean search area | p10 .. p90 | share of the map |
|---|---|---|---|
| test | 44.8 km² | 19.1 .. 70.8 km² | 21 % |
| dev (train + val) | 57.1 km² | 37.9 .. 75.0 km² | 26 % |
| whole map | 215.8 km² | | 100 % |

  (the test crop centres lie 0.5 to 2.5 km from the north edge, so the disc is clipped there; `area_frac_bin` reporting applies, as for Thermal-UAV.)
- **Recommendation:** primary = `prior_disc` 5 km on the **full** Bing map (what the problem statement describes, search area 9 to 35 % of the map), reported by `area_frac_bin`; secondary = `whole_map` (215.8 km², 11 x the test region) as the stress test. The original STGL protocol (retrieve only among the split's own satellite crops, 19.4 km² for test) is easier than both.

### Which map
**Provenance caveat.** `boson-nighttime` v1 ships only 512 px crops, no full map. The full Bing PNG comes from ThermalGen (separate licence). The STHN README lists a file with the same name (`maps/satellite/20201117_BingSatellite.png`), and our crops match it exactly, so it is the same imagery, but I have not verified that boson-nighttime itself (v3, not downloaded) distributes it. Two options:
- **A (boson-only):** stitch the map from `extended_database` (complete grid, no gaps): 9,088 x 11,852 px = 107.7 km², the left half of the Bing map. It contains every thermal block (test cols 1,400..9,397). The prior and whole-map areas in the table above were computed for the full 215.8 km² map and would shrink (not recomputed).
- **B (ThermalGen map):** the full 215.8 km² map, only if the ThermalGen terms (non-commercial research) are acceptable to the team.

Below, "the full Bing PNG" means option B; option A differs only in the map size.

The **full Bing PNG** (RGB, 1 m/px, 215.8 km²) through our O1 map prep as a GeoTIFF; no mosaic reconstruction from crops (the crops are exact windows of it, and the extended grid covers only the left half). Because the data has no georeference, step 2 must write the GeoTIFF with a **synthetic local metric CRS** (an arbitrary UTM zone with a fixed origin and 1.0 m pixels). The lat/lon fields will be synthetic; only metre errors are meaningful. `map_prep.gsd_m` = 1.0 (no resampling). Memory: the PNG is 647 MB as RGB, 15 GB RAM machine with ~4 GB free during this analysis, so prepare it in strips or when other jobs are closed.

### Query geometry and levels
Footprint 512 m, diagonal 724.1 m, native GSD 1.0 m. With `target_cells` 24 and `min_input_gsd_ratio` 0.7 (levels must have cell/14 ≥ 0.7 m/px, i.e. cell ≥ 9.8 m):

| level | input GSD (cell/14) | allowed | n (odd canvas) | |ln(n/24)| |
|---|---|---|---|---|
| 8 m | 0.57 m | no (upsampling) | 91 | |
| 16 m | 1.14 m | yes | 47 | 0.67 |
| **32 m** | 2.29 m | yes | **23** | **0.04** |

So the adaptive rule picks **32 m for every query** (all crops share one scale). Encode **16 and 32 m** (`levels_m: [16, 32]`; 32 is the operating level, 16 is for a level ablation). Cell counts: 32 m = 742 x 284 = 0.21 M cells, 16 m = 1,484 x 568 = 0.84 M cells (128 dims fp16: 54 / 216 MB). **Fine stage: 1.0 m/px** (`verify.gsd_m: 1.0`) because query and map are both 1 m/px; 0.6 m would upsample both 1.7x and add nothing; 2.0 m is the speed variant (cf. EXP-019).

### Evaluation sets without near-duplicates
Greedy selection with minimum centre spacing S (S = 512: footprints do not overlap; neighbours at spacing S overlap by 1 - S/512 in one axis). "Merged" = one query per ground place (any flight); "per flight" = the selection is made within each flight, so a place can occur in up to three flights. Rows with under 95 % valid thermal data were excluded.

| S (px) | worst neighbour overlap | test merged | test per flight (sum) | train merged | val merged | dev per flight (train + val) |
|---|---|---|---|---|---|---|
| 512 | 0 % | 34 | 28 + 34 + 26 = 88 | 17 | 18 | 46 + 46 = 92 |
| 384 | 25 % | 70 | 158 | 31 | 30 | 80 + 80 = 160 |
| 256 | 50 % | 127 | 287 | 60 | 63 | 136 + 136 = 272 |
| **192** | 62 % | 226 | **499** | 103 | 102 | **247 + 247 = 494** |
| 128 | 75 % | 509 | 1,140 | 219 | 223 | 568 + 568 = 1,136 |
| 64 | 87 % | 2,166 | 5,046 | 955 | 939 | 2,496 + 2,496 = 4,992 |

- **Strictly non-overlapping sets are tiny: ~34 places in test, ~35 in dev** (88 / 92 counting each flight). The "quick ~400-500" target cannot be met without overlap; it needs S = 192 per flight (test 499, dev 494, neighbours still overlap 62 %), or S = 128 merged (test 509, 75 % overlap).
- Proposed sets (as in Thermal-UAV): **smoke** 10 queries at S ≥ 512 spread over the flights; **quick** S = 192 per flight (~500); **confirm** S = 128 per flight (~1,140; at the 6.4 s/image of EXP-023 that is 2 h); **full** = all rows (dev 26,022 rows, test 26,568; the test one needs `--confirm-test`).
- **Dev = train + val, locked test = test**, picked from rows whose 512 footprint does not intersect the other side (drops 640 test rows, 2.4 %). `region_group` for the gate's grouped folds = flight x east-west band; paired bootstraps should resample whole blocks (a `sub_flight` of flight x ~2 km band). With three flights over the same ground, a block must keep all flights of that ground together or the CIs are too tight.
- A 192-px spacing with three flights means the same place can be queried three times: report results also **by flight** (time of night).

### What cannot be tested on this data (report honestly)
- **Raw radiometry**: images are 8-bit, contrast-stretched mosaic crops; no 16-bit, no AGC behaviour.
- **Camera geometry**: no lens distortion, perspective, roll/pitch or yaw error; crops are orthorectified, exactly north-up. Rotation search, attitude-based normalisation and homography warping are trivially the identity; heading robustness (±30°) and the Thermal-UAV-style `heading_correction` cannot be tested.
- **Altitude and scale**: one scale (1.0 m/px) for every query, so the altitude range, the adaptive-level rule across scales and any scale search are not exercised. No AGL exists (the pipeline needs a nominal AGL that gives 1.0 m/px).
- **Day imagery**: all night (9 PM to 4 AM), thermal-only; no day/night split. The gate's `day_night` feature is constant.
- **Native Boson 640 x 512 frames**: no frame-to-frame effects, no single-frame noise or vignetting; mosaic artefacts instead (SfM blur and seams, black no-data wedges, registration error).
- **Ground truth quality**: the truth is the mosaic-to-Bing registration, not GNSS; its error is unknown (a quick check is to compare MINIMA-LoFTR's refined centre with the crop centre on a few hundred queries; I did not do it). The "within 1σ" sigma bands need a footprint-based σ (Thermal-UAV uses per-image AGL and footprint); for fixed 512 m crops σ is one constant that must be defined in step 2.
- **Terrain diversity**: one desert region, one map date, one satellite vendor shared by map and truth, three flights of the same night. No urban, no seasons, no cross-region generalisation, and the test blocks are mostly featureless dunes (a hard, self-similar case; do not read the numbers as general).
- **Time and sensor shifts between map and thermal**: the Bing image is 2020-11-17; the thermal dates are not stated.

### Decisions I need from you for STEP 2
1. Map source: A (stitch the left half, 107.7 km², from `extended_database`, boson-only) or B (ThermalGen full map, separate terms)?
2. A synthetic local CRS for the GeoTIFF (lat/lon synthetic), with `map_prep.gsd_m: 1.0`?
3. Prior: `prior_disc` 5 km on the full map as the default, `whole_map` as an extra set?
4. Sets: smoke 10, quick S = 192 per flight (~500), confirm S = 128 per flight (~1,140), full; dev = train + val, locked test = test with the 512 buffer?
5. Extract only the selected query crops from the h5 into small single-channel PNGs under `data/boson_nighttime/queries/` (a few hundred MB), instead of reading the h5 online?

## How these numbers were obtained

Read-only scripts in the session scratchpad (h5 structure, names, pixel statistics, crop-to-map equality against the
Bing PNG and the six mosaics, per-flight valid masks, coverage, greedy spacing counts, prior-disc areas, figures).
Rerunning needs `uv run --no-project --with h5py --with numpy --with pillow --with matplotlib python -I <script>`.
