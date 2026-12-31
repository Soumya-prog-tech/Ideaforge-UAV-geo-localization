# UAV-VisLoc — dataset audit (Stage 0)

Dataset root: `data/UAV_VisLoc/`. Sources: `README_dataset.txt`, the paper (arXiv 2405.11936,
Table II), the GitHub issue threads (IntelliSensing/UAV-VisLoc #1–#11), and our own measurements.
Reproduce with `scripts/inspect_dataset.py` (throwaway; commands at the end). Figures are in
`outputs/audit/`.

Confidence tags: **[doc]** stated in the dataset docs · **[measured]** computed from the data ·
**[inferred]** our interpretation, with how sure we are.

---

## Layout

```
data/UAV_VisLoc/
├── README_dataset.txt
├── satellite_ coordinates_range.csv      # NB: filename contains a space
├── 01/  01.csv  satellite01.tif  drone/01_0001.JPG …
├── …
├── 09/  09.csv  satellite09_01-01.tif  satellite09_01-02.tif
│                satellite09_02-01.tif  satellite09_02-02.tif  drone/…
└── 11/  11.csv  satellite11.tif  drone/…
```

11 sites, one flight per site (by date), 6,774 drone images in total. The paper/README says
6,742. Each CSV has exactly one row per image file.

| Site | Region (CSV) | Images | Drone px | Disk |
|---|---|---|---|---|
| 01 | Changjiang-20 | 817 | 3976×2652 | 1.8 GB |
| 02 | Changjiang-23 | 1071 | 3976×2652 | 2.5 GB |
| 03 | Taizhou-1 | 768 | 3976×2652 | 3.2 GB |
| 04 | Taizhou-6 | 738 | 3976×2652 | 2.6 GB |
| 05 | Yunnan | 473 | **3000×2000** | 0.6 GB |
| 06 | Zhuxi | 344 | 3976×2652 | 0.75 GB |
| 07 | Donghuayuan | 30 | **3000×2000** | 30 MB |
| 08 | Huzhou-3 | 1033 | 3976×2652 | 3.0 GB |
| 09 | Huzhou-3 (paper: Huzhou-6) | 766 | 3976×2652 | 5.3 GB |
| 10 | Huailai | 144 | **3000×2000** | 0.2 GB |
| 11 | Shandan | 590 | 3976×2652 | 2.6 GB |

- Drone images **[measured]**: all are baseline JPEG, RGB, 8 bit/channel, 0.3–2.9 MB (median about
  1–2 MB). Every image within a site has the same resolution. There are **two cameras or resolutions**:
  3976×2652 at 8 sites and 3000×2000 at sites 05, 07 and 10. Both have a 3:2 aspect ratio.
- The JPEGs were re-encoded as bare JFIF: **no EXIF, no XMP, no GPS tags** (checked every marker segment).

## Metadata

**Columns** (`NN.csv`, comma-separated, with header):
`num, filename, date, lat, lon, height, Omega, Kappa, Phi1, Phi2`. Site 07 has only
`num, filename, date, lat, lon, height` (no attitude at all).

| Column | Meaning | Units / convention | Evidence |
|---|---|---|---|
| `lat`, `lon` | **Image centre** ground point | WGS84 degrees | **[doc]** README: "coordinates of the center of the drone image"; paper Fig. 1 likewise. Caveat below |
| `height` | Flight height | m, **above sea level** | **[measured]**, high confidence (see Altitudes) |
| `Omega` | Pitch **[doc]** | degrees; sign convention unknown | — |
| `Kappa` | Roll **[doc]** | degrees; sign convention unknown | — |
| `Phi1` | Yaw / heading, "higher confidence" **[doc]** | degrees, **0 = north, clockwise**, (−180, 180] | **[measured]** |
| `Phi2` | Yaw, lower confidence **[doc]** | same convention | **[measured]** |
| `date` | Capture time | ISO `YYYY-MM-DDTHH:MM:SS` (site 07: `2018071250114`, probably 2018-07-12 05:01:14) | — |

**Value ranges** (whole dataset) **[measured]**:
- Omega: −14.2 to 23.6°. |Omega| median 1.3°, p99 6.3°.
- Kappa: −11.2 to 11.6°. |Kappa| median 1.2°, p99 7.9°.
- So the camera is close to nadir. The largest angles occur during the climb at site 11.
- Phi1 and Phi2 cover the full circle.

**Yaw convention [measured]:**
- *Against the direction of travel.* We compared yaw with the GPS bearing between consecutive frames, using
  0 = north and clockwise. **Phi2** matches the motion direction at every site (median difference
  0°, p90 ≤ 3.8°), so it is most likely the **course over ground**. **Phi1** differs from it by up to
  ~20° (p90 4–34° depending on site), which is what the true aircraft heading looks like under
  crosswind (crab angle).
- *Against the image.* Guided SIFT matching against the map (16 confident matches at sites 03, 04
  and 11) gives image rotation − Phi1 = median 1.9°, max 7.8°. For Phi2 the figures are 2.3° and 11.7°. **The top edge of the
  image points along Phi1** (forward), and the long image side is across-track.
- This **contradicts the paper's Table II footnote** ("flight direction due east → Phi = 0°").
  The data clearly uses 0 = north, clockwise.

**Example rows** (first / middle / last per site):

```
01_0001  2018-09-17T12:44:21  29.760960 115.974797  405.76   2.25  -0.28  163.88  178.53
01_0409  2018-09-17T13:16:05  29.712673 115.985113  405.41  -2.11   2.55   31.97    1.95
01_0817  2018-09-17T13:50:24  29.772341 115.993352  406.60   0.03  -3.20   27.26    2.50
02_0001  2018-09-18T11:29:28  29.799571 116.040695  405.80   1.09  -2.57  167.38  177.69
02_0536  2018-09-18T12:11:26  29.743435 116.050963  404.21   0.62   1.70    3.66   -2.22
02_1071  2018-09-18T12:49:45  29.815422 116.059259  405.87  -2.41   0.76    6.03   -1.27
03_0001  2018-10-23T08:32:25  32.304627 119.896885  466.52   0.77  -0.77  -39.29  -52.53
03_0385  2018-10-23T09:10:53  32.297820 119.890674  465.82  -0.23  -2.63  -37.37  -49.49
03_0768  2018-10-23T09:49:28  32.292835 119.885872  466.38   0.46   0.81  122.50  127.19
04_0001  2018-10-24T12:27:26  32.155560 119.928901  545.22  -3.44  -2.45   -0.15   -8.24
04_0370  2018-10-24T13:03:44  32.166200 119.938653  543.51   1.01   3.44  -10.27  -10.87
04_0738  2018-10-24T13:39:55  32.158746 119.949264  543.34  -1.99   0.99  171.52  171.52
05_0001  2016-06-27T16:05:28  24.665890 102.341251 2315.22  13.73  -1.51   91.12   78.00
05_0237  2016-06-27T16:19:16  24.657880 102.341847 2313.06   0.68  -5.27  103.68   89.78
05_0473  2016-06-27T16:32:19  24.651142 102.341286 2313.22  -0.46  -2.08 -108.97  -89.28
06_0001  2022-10-09T11:00:05  32.351541 109.646761  838.48  -0.18   5.44  173.37  162.98
06_0173  2022-10-09T10:47:58  32.356239 109.652204  840.19  -2.86   0.02  171.74  163.78
06_0344  2022-10-09T11:00:02  32.352062 109.646590  838.34   0.61   2.93  174.72  164.44
07_0001  2018071250114        40.339832 115.799687  689.56   (no attitude)
07_0016  2018071250202        40.339859 115.795518  688.91
07_0030  2018071250244        40.339878 115.791625  688.90
08_0001  2019-06-14T15:59:51  30.945347 120.144597  551.90  -5.36   1.12   98.34  103.60
08_0517  2019-06-14T16:53:38  30.918819 120.236190  551.60  -1.39   2.01  -81.06  -79.27
08_1033  2019-06-14T17:41:23  30.923157 120.140197  551.67  -0.41   0.00  -79.86  -80.23
09_0001  2019-06-15T13:41:49  30.924136 120.146030  546.55   1.09  -0.85  -53.70  -50.35
09_0384  2019-06-15T14:15:22  30.991700 120.038623  546.01   3.53  -1.17  126.40  127.20
09_0766  2019-06-15T14:45:57  30.915032 120.136049  546.68   1.91  -0.91  127.42  130.55
10_0001  2018-09-05T17:28:06  40.350599 115.776997  772.42   1.39   2.11 -168.49  160.14
10_0073  2018-09-05T17:34:03  40.352678 115.783563  773.48   2.83   2.76 -176.96  160.77
10_0144  2018-09-05T17:39:22  40.354237 115.788411  772.76   1.97   2.23  -31.71  -23.63
11_0001  2023-10-19T10:37:59  38.809514 101.039514 1970.83  13.44  11.63   95.99   90.14
11_0296  2023-10-19T11:22:33  38.832719 101.017501 2573.49  -2.19   1.91  -89.71  -91.19
11_0590  2023-10-19T11:59:09  38.811250 101.017501 2573.89   2.31   3.30  -90.93  -90.84
```

**Lat/lon accuracy [measured + issue #5]:**
- The guided matches put the true image centre a median **21 m** from the given lat/lon
  (p90 38 m, max 47 m, n = 16).
- Users in issue #5 hand-labelled images and report 24–48 m mean error per site. They also note
  that the trajectories are suspiciously straight, as if they were setpoints.
- Community re-annotations exist: EdvardSire/UAV-VisLoc#1 (site 04) and github.com/Sea-hy/VistaLoc-Set.

**Sequences [measured]:**
- Each site is one flight flown as a lawn-mower pattern.
- Frames are 3–7 s apart, spaced 60–130 m (median per site). With the footprints below, that gives
  **~70–75% forward overlap** between consecutive frames.
- Longer gaps (38–609 s) are turns between flight lines.

**Quirks:**
- Site 06: rows 93–98 have height ≈ 499 m with the ground at ≈ 514 m, so these frames were taken on the ground.
  They have duplicate coordinates and lie outside the map. Timestamps in site 06 are not monotonic in `num` order.
- Site 11: the first two frames are taken during the climb (AGL ≈ 190 and 620 m).
- Site 08: `num` ≠ the number in the filename for 813 rows (`num` has gaps). Use `filename` as the key.

## Satellite maps

All maps are **GeoTIFFs** with embedded georeferencing **[measured]**: CRS **EPSG:4326 (geographic
lat/lon)**, north-up affine transform (no rotation, no GCPs), 3-band uint8 RGB, uncompressed, 256×256
tiles, no overviews.
- The pixel size is 2.6822e-6° in both axes (= 360°/2²⁷, Google zoom-19 resolution) **[inferred]**.
  In metres this is **0.298 m N–S**, and **0.23–0.27 m E–W** (shrinking with cos(lat)). Pixels are
  therefore *not square in metres*.
- Imagery source per the paper is Google Earth/Maps, captured 2021–2024.

| File | Size on disk | Pixels (W×H) | Extent (E–W × N–S) | GSD E–W / N–S (m) |
|---|---|---|---|---|
| satellite01.tif | 805 MB | 9774×26762 | 2.5 × 8.0 km | 0.259 / 0.298 |
| satellite02.tif | 1.19 GB | 11482×34291 | 3.0 × 10.2 km | 0.259 / 0.298 |
| satellite03.tif | 2.58 GB | 35092×24308 | 8.8 × 7.3 km | 0.252 / 0.298 |
| satellite04.tif | 2.11 GB | 18093×38408 | 4.6 × 11.5 km | 0.252 / 0.298 |
| satellite05.tif | 175 MB | 9394×6144 | 2.6 × 1.8 km | 0.271 / 0.298 |
| satellite06.tif | 245 MB | 8082×9780 | 2.0 × 2.9 km | 0.252 / 0.298 |
| satellite07.tif | 2.4 MB | **3000×170** | 0.7 × **0.05** km | 0.227 / 0.297 |
| satellite08.tif | 2.14 GB | 43421×16294 | 11.1 × 4.9 km | 0.256 / 0.298 |
| satellite09_*.tif (2×2 tiles) | 4.47 GB | 44800×33280 combined | 11.5 × 9.9 km | 0.256 / 0.298 |
| satellite10.tif | 102 MB | 6593×5077 | 1.5 × 1.5 km | 0.227 / 0.298 |
| satellite11.tif | 1.48 GB | 29592×16582 | 6.9 × 5.0 km | 0.232 / 0.298 |

`satellite_ coordinates_range.csv` duplicates the bounds. Its columns are
`mapname, LT_lat_map, LT_lon_map, RB_lat_map, RB_lon_map, region` (top-left and bottom-right corners).
It matches the GeoTIFF bounds except for site 09: the CSV has a single `satellite09.tif` row, and
the tile mosaic's west/north edges sit about 30 m beyond it. **Use the GeoTIFF transforms.** The
paper's pixel sizes for sites 06 and 09 differ from the files (issue #10); the files are self-consistent.

**Containment [measured]** (every image's lat/lon against every map's bounds):
- All images fall inside their own site's map, except **6 at site 06** (the on-ground rows) and **2 at site 07**.
- **89 site-08 images lie inside map 09, and 38 site-09 images lie inside map 08.** The two maps overlap.
- Distance from image centre to the map edge: the median is 350–2,800 m depending on site, and the
  minimum is under 100 m at sites 05, 06, 07 and 10. Some footprints therefore run off the map.
- Region proximity: 07 and 10 are about 1 km apart (both near Huailai). 01 and 02 are about 6 km apart
  on the same river. 03 and 04 are about 10 km apart.

## Camera

- **No intrinsics, focal length, sensor size, FOV or distortion are given anywhere.** The README,
  the paper and the EXIF (stripped) all lack them. Issues #1, #4, #8 and #11 ask for them; there has been no answer.
- Platform: the paper says "multi-rotor and fixed-wing"; which platform flew which site is not stated.
- **Empirical HFOV for the 3976×2652 camera [measured]: 52.5°** (IQR 51.8–53.3°).
  - Taken from 16 guided SIFT matches at sites 03, 04 and 11, using AGL = height − SRTM ground.
  - The implied VFOV is ≈ 36°, and f ≈ 3976 / (2·tan 26.2°) ≈ **4,040 px**.
  - GSD ≈ 0.98·AGL / 3976 → 0.10–0.19 m/px, consistent with the paper's "0.1–0.2 m/px".
- **3000×2000 camera (sites 05, 07, 10): FOV unmeasured.** SIFT failed at every guess from 35° to 85°.
  The visual check at site 05 looks about right at 52°, but treat that as unverified.
- Lens distortion: not measured. Straight roads look straight at a glance, so distortion is probably mild.

## Altitudes

Height is **ASL** (high confidence). Evidence:
- Site 06's on-ground frames read 499 m where the SRTM ground is 514 m.
- At site 05, height is 2,313 m with the ground at 1,923 m. At site 11, height is 2,573 m with the ground at 1,782 m.
- Most decisively, guided matching at site 11 only gives scale ≈ 1.0 when we use AGL = height − 1782.
  Treating the height as AGL would be off by 3.2×.
- The ASL vs AGL vs take-off question in issue #6 is unanswered by the authors.

AGL estimate = height − SRTM 30 m elevation at **one point per site** (a single
api.opentopodata.org query; flat sites are fine, hilly sites less so). Each flight is flown at an
almost constant height (std ≤ 1 m except at sites 06 and 11). Footprints assume HFOV 52.5° and a 3:2 aspect ratio:

| Site | Height (ASL) median | Ground (SRTM) | **AGL est.** | Footprint W × H | GSD |
|---|---|---|---|---|---|
| 01 | 406 | 10 | 396 | 390 × 260 m | 0.10 m/px |
| 02 | 406 | 10 | 396 | 390 × 260 m | 0.10 |
| 03 | 466 | 3 | 463 | 455 × 305 m | 0.11 |
| 04 | 544 | 3 | 541 | 535 × 355 m | 0.13 |
| 05 | 2313 | 1923 | 390 | 385 × 255 m* | 0.13* |
| 06 | 839 | 514 | 325 | 320 × 215 m | 0.08 |
| 07 | 689 | 499 | 190 | 185 × 125 m* | 0.06* |
| 08 | 551 | 5 | 546 | 540 × 360 m | 0.14 |
| 09 | 546 | 84 (?) | 462 (maybe ~540) | 455–530 × 305–355 m | 0.11–0.13 |
| 10 | 773 | 482 | 291 | 285 × 190 m* | 0.10* |
| 11 | 2573 | 1782 | 791 | 780 × 520 m | 0.20 |

\* 3000×2000 camera with unverified FOV. For site 09, the single SRTM point (84 m) probably landed on a hill;
the area is mostly ~5 m. The **real AGL range is ~190–790 m**; the paper's "400–2000 m" is ASL.

Histogram: `outputs/audit/height_hist.png` (ASL and AGL estimate per site).

## Visual check

`outputs/audit/visual_siteNN.png`: three images per site. Columns:
- the UAV image;
- the map crop centred on the given lat/lon, rotated so that Phi1 points up, and sized to the
  predicted footprint (HFOV 52°, AGL as above);
- north-up 3× context with the footprint box and a Phi1 arrow.

Guided SIFT results: `outputs/audit/sift_check.csv`.

- **Lat/lon, scale and heading make sense** wherever there is structure to compare. Clear examples are 01_0409,
  05_0237, 05_0355, 06_0085, 08_0259 and 09_0383. In each, the content, orientation and scale agree with
  the image to within tens of metres.
- **Many frames have no usable texture or have changed:**
  - open water (01_0205, 01_0613: the Yangtze);
  - continuous forest (09_0192, 09_0575);
  - farmland that differs by season or year (site 10: green crops vs bare soil on the map; site 08).
  - The drone images are 2016–2023 and the maps 2021–2024, a 0–7 year gap.
- **Some frames visibly do not match** at the given position. For example, in 06_0175 the drone image shows a river,
  while the map crop shows a village road (issue #10 reports site 06 problems).
- **Site 07 is unusable**: the map is a 50 m-tall strip, and the drone images have no attitude.
- Automatic SIFT matching succeeded confidently on only 16 of ~105 tries, and only at 03, 04 and 11.
  This is a rough indicator of how hard raw keypoint matching is across the seasonal gap. It is not a pipeline result.

## Gaps and risks

Each item lists options. *Recommendation* is my suggestion; the decision is yours.

1. **No intrinsics, FOV or distortion.**
   - (a) Use the measured pinhole HFOV 52.5° for the 3976 px camera, with no distortion.
   - (b) Calibrate f (plus k1) per camera by fitting matches to the map on a calibration subset of training sites.
   - (c) Treat scale as unknown and search over it (already partly covered by ±1 pyramid level in O4).
   - *Recommendation:* (a) now, (b) for the 3000×2000 camera before it is used in evaluation, and keep (c)'s ±1 level regardless.

2. **Height is ASL, not AGL.**
   - (a) Subtract a per-site constant ground elevation (what this audit did).
   - (b) Per-image ground elevation from a locally downloaded DEM (SRTM / Copernicus GLO-30 tiles, fetched once, no runtime API).
   - (c) Estimate AGL from the image-to-map scale.
   - *Recommendation:* (b). It is cheap and also covers hilly sites (05, 06, 09, 11). Also ask the organisers whether competition altitude is AGL (open question 4).

3. **Ground-truth lat/lon noise (~20 m median, up to ~50 m).**
   - (a) Accept it: it is well inside the 100 m scoring bin.
   - (b) Use the community re-annotations where they exist (site 04, VistaLoc-Set).
   - (c) Refine the ground truth ourselves via matching, keeping only confident cases.
   - *Recommendation:* (a) for scoring. Don't treat sub-50 m differences between methods as meaningful, and don't use it as pixel-exact supervision without (c).

4. **What lat/lon refers to.** The docs say image centre. With |tilt| ≤ 6° (p99), the gap to the UAV nadir is ≤ ~0.1·AGL (≤ 80 m).
   - (a) Treat it as the image centre (documented).
   - (b) Treat it as the UAV position and project it with attitude.
   - *Recommendation:* (a). The measured offsets don't show a tilt-correlated bias, and the documentation says centre.

5. **Attitude conventions.** Pitch/roll signs are unknown, Phi has two versions, and the paper's yaw definition contradicts the data.
   - (a) Assume a nadir camera, use Phi1 as the heading of the image top (0 = N, clockwise), and ignore Omega/Kappa.
   - (b) Fit Omega/Kappa signs empirically (regress homography tilt against them).
   - (c) Use Phi2 (course over ground) as a fallback when Phi1 is missing or noisy.
   - *Recommendation:* (a) now, plus the ±5–10° rotation search already in step 3. Try (b) later only if tilt matters.

6. **Site 07 is unusable** (50 m-tall map, no attitude, 30 images).
   - (a) Drop it.
   - (b) Keep it for nadir-only, no-yaw robustness tests with no localisation scoring.
   - *Recommendation:* (a).

7. **Maps are small compared with the 5 km prior.** Maps are 1.5–11.5 km across, while the prior disc
   is 10 km in diameter plus the footprint, so simulated windows often fall off the map.
   - (a) Clip the window to the map (pad as nodata) and sample the prior uniformly in the disc as planned.
   - (b) Use a smaller prior radius per site that fits the map.
   - (c) Run the full 5 km protocol only on the larger maps (03, 04, 08+09, 11) and a reduced radius on the rest.
   - *Recommendation:* (a) as the default, with (c) as an extra report, because (a) keeps the competition protocol and stays honest about map coverage.

8. **Training/test leakage between sites.** 08 and 09 overlap; 07 and 10 are ~1 km apart; 01/02 and 03/04 are neighbours.
   - (a) Split by region groups {01,02}, {03,04}, {05}, {06}, {07,10}, {08,09}, {11}: 7 groups.
   - (b) Split by individual site.
   - *Recommendation:* (a).

9. **Untexturable or changed scenes** (water, forest, seasonal farmland, 0–7 year gap).
   - (a) Keep them all. They are exactly what the confidence and no-match stages must learn to refuse.
   - (b) Tag them (e.g. texture/edge-density heuristic) so results can be reported per tag.
   - (c) Exclude them from early development.
   - *Recommendation:* (a) + (b).

10. **Site 09 is four tiles, and the CSV bounds differ from them.**
    - (a) Mosaic the tiles in O1 (VRT or merge) using the GeoTIFF transforms.
    - (b) Treat each tile as its own map.
    - *Recommendation:* (a).

11. **Geographic CRS with non-square metre pixels; sites span UTM zones 47–51** (sites 08/09 lie east of 120°E, i.e. zone 51).
    - (a) Reproject each map to its own UTM zone in O1, as planned.
    - (b) A local equirectangular projection per map.
    - *Recommendation:* (a). It is already in the design; just pick the zone per map.

12. **CSV quirks.** These are: on-ground and out-of-order rows at site 06, climb frames at site 11, `num` gaps at site 08, a different date format at site 07, a space in the coordinates-range filename, and 6,774 images vs the 6,742 the paper reports.
    - (a) Handle them in the loader: key on `filename`, drop frames with AGL < 100 m, flag climb frames.
    - (b) Keep everything and let evaluation filter.
    - *Recommendation:* (a), with the dropped rows listed in a log.

13. **No IR data.** UAV-VisLoc is EO only; the IR branch needs other datasets (Boson-nighttime etc.). This is not something to fix here, only a reminder.

---

### Commands used

```bash
cat data/UAV_VisLoc/README_dataset.txt "data/UAV_VisLoc/satellite_ coordinates_range.csv"
head -4 data/UAV_VisLoc/NN/NN.csv; ls; du -sh            # per site
uv run python - <<EOF ... EOF     # rasterio: CRS/transform/bounds; PIL: sizes, modes, EXIF; JPEG markers
gh api repos/IntelliSensing/UAV-VisLoc/issues/N[/comments]   # issue threads
curl "https://api.opentopodata.org/v1/srtm30m?locations=<11 site centres>"   # one query
uv run python scripts/inspect_dataset.py meta     # columns, ranges, yaw vs motion, containment
uv run python scripts/inspect_dataset.py hist     # outputs/audit/height_hist.png
uv run python scripts/inspect_dataset.py sift     # outputs/audit/sift_check.csv
uv run python scripts/inspect_dataset.py visual 52   # outputs/audit/visual_siteNN.png
```

---

## Decisions (Stage 0.5)

These resolve the "Gaps and risks" above. Configs: `configs/cameras_uav_visloc.yaml`,
`configs/splits_uav_visloc.yaml`, and the `uav_visloc:` block in `configs/default.yaml`.
The clean table is `data/processed/uav_visloc_meta.parquet` (`scripts/build_uav_visloc_meta.py`);
dropped and flagged rows go to `outputs/audit/dropped_rows.csv`.

1. **Camera A (3976×2652)** is a nadir pinhole with HFOV 52.5° and no distortion. The code derives f =
   3976 / (2·tan 26.25°) ≈ **4030 px**. (The 4,040 px quoted above used 26.2°; the difference is 0.2 %.)
   **Camera B (3000×2000, sites 05 and 10)** is **uncalibrated** and excluded from evaluation until a later stage calibrates it.
   Its footprint and GSD are NaN in the table. The pipeline keeps its scale search regardless.
2. **Height is ASL.** AGL = height − ground elevation per image, sampled bilinearly from local
   Copernicus DEM GLO-30 tiles (`data/dem/`, fetched by `scripts/download_dem.py`; helper
   `geoloc.io.dem.DEM`). Caveats:
   - GLO-30 is a *surface* model (roofs, canopy) referenced to the EGM2008 geoid.
   - The drone height's vertical datum is unknown. If it is ellipsoidal, AGL carries a constant per-site offset.
     Matching scale ≈ 1.0 at site 11 suggests any such offset is small.
3. **lat/lon = image centre.** We accept the ~20–50 m ground-truth noise and don't treat differences under 50 m as meaningful.
4. **Heading = Phi1** (0 = north, clockwise; the direction of the image top). The camera is treated as nadir and Omega/Kappa are ignored for now.
5. **Site 07 is dropped.** Frames with AGL < 100 m are dropped (the 6 on-ground rows at site 06).
   Frames more than 50 m from the flight's median ASL are flagged `climb` (the first 2 frames at site 11).
   The climb rule uses ASL, not AGL, because AGL varies with terrain (site 11: 660–840 m at cruise).
6. **Prior:** uniform in a 5 km disc with a fixed seed, and the search window clipped to the map.
   Results are also reported separately on the large maps 03+04, 08+09 and 11.
7. **Splits by region group:** {01,02}, {03,04}, {05}, {06}, {10}, {08,09}, {11}.
   **Locked test = {03,04} + {11}** (2,096 images). Development is everything else
   (4,642 images, of which 4,025 are from camera A). We checked this choice before locking it:
   - *For:* the test set holds the unique arid, high-altitude site (11), so it tests generalisation to unseen
     terrain, as the competition map will. Site 04 has a community re-annotation for cleaner ground truth.
     Development keeps the hardest content (open water at 01/02, forest at 08/09, hilly 06), which is
     what the confidence and no-match stages must learn to refuse.
   - *Accepted costs:*
     - Development has **no real frames above ~550 m AGL**. Higher altitudes must come from synthetic queries (O2/O5).
     - The full 5 km protocol on development runs on **one** large map (08+09).
     - The 03/04 imagery is hazy, which makes it low-contrast rather than featureless, so its texture tags skew low.
8. **Site 09 map = mosaic of its 4 tiles** (GeoTIFF transforms, not the CSV bounds). Each map gets its own UTM zone.

### Results of the clean build

**AGL with per-image DEM** vs the one-point SRTM estimate above (median, m):

| Site | 01 | 02 | 03 | 04 | 05 | 06 | 08 | 09 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|
| One-point estimate | 396 | 396 | 463 | 541 | 390 | 325 | 546 | 462 | 291 | 791 |
| Per-image DEM | 388 | 390 | 462 | 540 | 374 | 308 | 549 | **544** | 294 | 779 |
| p5–p95 | 373–393 | 372–394 | 457–465 | 537–542 | 240–401 | 267–342 | 545–551 | 517–546 | 287–298 | 657–841 |

- Site 09 is resolved: the single SRTM point had landed on a hill (84 m). The site is ~3 m ground and **~544 m AGL**,
  the same flight height as 08.
- Hilly sites vary a lot within one flight: 05 (240–401 m), 06 and 11 (657–841 m). Using a per-image DEM matters there.

**Texture** (`texture_score` = mean Sobel gradient magnitude of the image at 512 px width; tags use global
tercile thresholds 0.113 / 0.179):
- Lowest scores are open water.
- Low scores are mostly hazy farmland (03/04) and water edges.
- High scores are towns and hills (05, 11, 01's city).
- The score measures local contrast, not matchability. Haze lowers it, and forest canopy raises it.
