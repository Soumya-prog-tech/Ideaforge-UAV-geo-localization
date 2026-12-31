# Matchers for fine matching (step 4)

Registry: `geoloc/verify/matchers.py` (`MATCHERS`, `UNAVAILABLE`, `make_matcher`, `matcher_status`). Pick one with
`verify.matcher`. Both tiles are grayscale, north-up, at the same GSD (`verify.gsd_m`); a matcher only returns point
pairs, the fit (MAGSAC++, `verify.model`), the plausibility checks and the re-ranking are shared
([FINE.md](FINE.md)). **No weights are downloaded by the pipeline for the cross-modal matchers**: they are read from
local files; a missing file raises `MatcherUnavailable`. SuperPoint+LightGlue and LoFTR (outdoor) still use the torch
hub cache of the existing code (first use downloads once, then it is cached; both are cached on this machine).

Licences: **verified** = read from the installed package metadata or a README on this machine; **not checked** = no
lookup was made (no network use for this document) and the licence must be confirmed before the weights are used
beyond research. The Thermal-UAV dataset itself is Apache-2.0, "for academic research purposes" (its README).

## Available

| name | code (source, licence) | weights (file, size, licence) | notes |
|---|---|---|---|
| `sift` | OpenCV 5.0.0.93 SIFT, ratio test + mutual NN. Apache-2.0 (verified) | none | baseline, CPU, no network. ~4-18 matches on thermal vs RGB: rarely verifies |
| `superpoint_lightglue` | LightGlue package (github.com/cvg/LightGlue). Apache-2.0 (verified) | `superpoint_v1.pth` 5.2 MB (Magic Leap SuperPoint weights: non-commercial research licence, as stated in `geoloc/verify/README.md`), `superpoint_lightglue_v0-1_arxiv.pth` 47.5 MB (not checked); torch hub cache `~/.cache/torch/hub/checkpoints/` | keypoint matcher, EO default |
| `loftr` | LoFTR through kornia 0.8.3 (github.com/kornia/kornia). Apache-2.0 (verified) | `loftr_outdoor.ckpt` 46.3 MB, torch hub cache (original LoFTR authors, zju3dv; licence not checked) | detector-free; invalid pixels filled with the tile mean |
| `minima_loftr` | the same kornia LoFTR network (the MINIMA checkpoint's keys equal kornia's once `matcher.` is removed: all 211 tensors load, checked) | `data/thermal_uav/checkpoint/MINIMA/minima_loftr.ckpt` 46,350,788 B, from the MINIMA project (github.com/LSXI7/MINIMA, "MINIMA: Modality Invariant Image Matching"). **Licence not checked** | cross-modal (infrared / visible) weights; config `verify.minima_loftr` (`weights`, `max_side`, `min_conf`) |
| `minima_xoftr` | XoFTR network (github.com/OnderT/XoFTR at e9635d8, the commit MINIMA pins; Apache-2.0, read from its LICENSE) vendored inference-only in `geoloc/verify/xoftr_net.py`, einops replaced by torch reshapes; output bit-identical to the original code on 3 real tile pairs (checked) | `data/thermal_uav/checkpoint/MINIMA/minima_xoftr.ckpt` 44,484,144 B, MINIMA repository Apache-2.0 (its README; the weights' own licence not stated separately); all 247 keys load strictly | processing as `loftr` (max_side 1024, mean fill); MINIMA's inference thresholds coarse 0.3 / fine 0.1, `min_conf` 0 |
| `xoftr` | the same vendored network | `weights/xoftr/xoftr_640.safetensors` 44,419,304 B, the original XoFTR 640 px weights from the Hugging Face mirror `image-matching-models/xoftr` @ 267abda (Apache-2.0; the authors' Google Drive copy was quota-blocked), sha256 4d5ed62e8b41f862ecc5c660e31f1c450402966623d6a28e85acf7fbd794cc69; 247 keys load strictly | as `minima_xoftr`; read with the repo's own safetensors reader |
| `uasthn` | **not a point matcher**: UASTHN (github.com/arplaboratory/UASTHN, ICRA 2025) regresses the thermal -> satellite homography (4 corners, two-stage IHN) and a CropTTA uncertainty. Inference code vendored in `geoloc/verify/uasthn_net.py` from commit 80ab6b5 (repository MIT, `local_pipeline/` Apache-2.0, both read from the LICENSE files) | `weights/uasthn/model.safetensors` 12,271,248 B (sha256 f8bf8967…884fc) + `config.json`, from hf.co/xjh19972/UASTHN at revision ce6a38b; trained on Boson-nighttime (night LWIR, US desert/farms, ~1 m/px). **Weights licence not stated on the model card** | own per-candidate path (`geoloc/verify/uasthn.py`, [FINE.md](FINE.md) "UASTHN"); config `verify.uasthn` |

### Fine-tuned XoFTR weights (synthetic UAV-VisLoc pairs)

`xoftr` also loads our fine-tuned checkpoint: set `verify.xoftr.weights` (EXP-063 / 064 do). The training code is on `train/xoftr-finetune`
(`docs/SYNTH_FINETUNE.md`). The file is **not in git** (`weights/*` is ignored); it lives in the **private** Hugging Face model repo
[`MAOW-ir/xoftr-ft-visloc-synthetic`](https://huggingface.co/MAOW-ir/xoftr-ft-visloc-synthetic) (model card: training data, split, scores, licence caveat):

```
hf download MAOW-ir/xoftr-ft-visloc-synthetic xoftr_ft_visloc_step4000.ckpt --local-dir weights/xoftr
```
(`hf auth login` first, with an account in the MAOW-ir organisation; `uvx --from huggingface_hub hf ...` needs no install.)
`xoftr_ft_visloc_step4000.ckpt`: 44,484,863 B, sha256 `a6e03b1073f419709cf04a4b0c412d09711ff79edba89877808e21f1a2dfbf1f`, 247 keys load strictly,
start = the original XoFTR weights above, step 4000 of 4,517 chosen on the synthetic validation split. Use `verify.gsd_m: 1.2` as in EXP-063.

### Query transform and answer gates (w8B, gate2, shipped gate)

The fine-tuned query transform Tungsten (t8k's w8B), t8k's synthetic-only second gate (gate2) and the base / shipped gates live in the **private** Hugging Face model repo
[`benzene-ir/geoloc-models`](https://huggingface.co/benzene-ir/geoloc-models) (model card with sha256, sources and training data of every file; derived from organiser imagery, team use only).
`uv run python scripts/download_models.py` downloads the pinned revision into `models/` (git-ignored) and verifies every sha256; `--list` shows the files.

## Not available here

| name | why | what is already local | how to enable |
|---|---|---|---|
| `minima_roma` | needs the `romatch` package (RoMa code, github.com/Parskatt/RoMa), which is not a dependency of this repo and was not installed | `MINIMA/minima_roma.pth` 445,638,463 B, `RoMa/dinov2_vitl14_pretrain.pth` 1,217,586,395 B, `RoMa/roma_outdoor.pth` 445,647,516 B (licences not checked) | add `romatch` to a dependency group, write `MinimaRomaMatcher` (dense warp + certainty -> point pairs), register it in `MATCHERS` and delete its `UNAVAILABLE` entry |
| `matchanything_eloftr` | the weights are in HF `transformers` format (`EfficientLoFTRForKeypointMatching`) and need a `transformers` commit newer than the released versions (stated in the model's README); `transformers` is not installed | `weights/matchanything_eloftr/model.safetensors` 64,263,488 B, **Apache-2.0** (its README, verified), code github.com/zju3dv/MatchAnything | install that `transformers` commit, write the matcher |

Also present and not wired: `MINIMA/minima_lightglue.pth` (47.5 MB), `MINIMA/minima_eloftr.ckpt` (64.4 MB), `CAMP/` (a
different task). They were not registered because nobody asked for them; `minima_lightglue` is the cheapest next
addition (the LightGlue package takes custom weights).

## Measured on thermal (thermal_quick, 466 images, top-5, 0.6 m/px, CLAHE; [FINE.md](FINE.md))

| matcher | verified images | rescued / broken | gate score | s per candidate |
|---|---|---|---|---|
| `superpoint_lightglue` | 16.3 % | 2 / 0 | 63.3 % | 0.07 |
| `loftr` | 45.3 % | 12 / 1 | 67.6 % | 0.18 |
| `minima_loftr` | 66.5 % | 21 / 2 | 70.7 % | 0.18 |
| `minima_xoftr` (EXP-034, RTX 5050) | 30 % | 8 / 1 | 65.5 % | 0.19 |
| `xoftr` (EXP-035, RTX 5050) | 57 % | 20 / 2 | 72.7 % | 0.22 |

`sift` was not run in the benchmark. MINIMA-LoFTR is the working choice for thermal; the original `xoftr` weights tie it
(with LoFTR's polarity hedge) at less time, while MINIMA's XoFTR checkpoint is clearly worse; see [FINE.md](FINE.md)
"EXP-030..036".

`uv run python -c "from geoloc.verify.matchers import matcher_status; print(matcher_status())"` prints the live
status; `tests/test_fine.py` runs a planted-shift check for every available matcher and checks that the unavailable
ones raise `MatcherUnavailable` with the reason.
