# Licence facts for DECLARATIONS.md: the XoFTR fine-tune that would go into models/ (collected 2026-11-07)

Facts with their source, not a legal reading. The owner of the fine-tune decides. "unknown" means: not found, not that it is free.

## What would be given to the organisers
`models/xoftr.ckpt` (the fine-tune F4: `xoftr_ft_visloc_step4000.ckpt`, sha256 a6e03b10...) and, derived from it, `models/xoftr_{backbone,coarse,fine}.onnx` and
the TensorRT engines built from those at start-up. Nothing else of ours is a trained model except the DINOv2 query transform Tungsten (`query_transform/all.npz`, fitted
on pairs cut from the organiser's maps / Thermal-UAV) and the gate.

## 1. The original XoFTR (what F4 started from)
| item | licence / terms | source |
|---|---|---|
| XoFTR code (github.com/OnderT/XoFTR) | **Apache-2.0** (repository sidebar + LICENSE file) | repository page |
| original pretrained weights (640 / 840 px, Google Drive) | **no licence stated** on the repository page | repository page |
| the copy we used, HF `image-matching-models/xoftr` (`xoftr_640.safetensors`) | model card says **apache-2.0**; the card says nothing about the origin of the file | HF model card |
| data the weights were trained on | pre-training: **KAIST** LWIR / visible pairs; fine-tuning: **MegaDepth** | XoFTR docs/TRAINING.md |
| KAIST multispectral dataset | project page shows badges "CC BY-NC-SA 4.0" and BSD 2-Clause, "see LICENSE.md" (not read): **probably non-commercial, share-alike; to confirm in LICENSE.md** | project page |
| MegaDepth | depth maps / SfM models **CC BY 4.0**; "the original images come with their own licenses" | Cornell project page |
| METU-VisTIR (XoFTR's own thermal dataset) | CC BY-NC-SA 4.0; the repository page does not say the released weights used it | repository page |

## 2. Our fine-tune F4 (`MAOW-ir/xoftr-ft-visloc-synthetic`, private HF repo; I could not read its model card from here)
Training data (docs/SYNTH_FINETUNE.md): **UAV-VisLoc** maps rendered to pseudo-thermal by our generator (36,136 pairs from sites 01, 02, 04, 06, 08, 10; 2,298 real UAV-VisLoc photos
among them); validation sites 05 and 11. **Thermal-UAV / NUDT (Changsha) is not in the fine-tune's pairs, but the pseudo-thermal generator was trained on real NUDT thermal**
("which flights is still to be confirmed with its author"). Never trained on the organiser's data (the "organiser dev data" in the freeze.py `--public-datasets` list applies to the
query transform Tungsten and the gate, not to F4: confirm).
| data | licence / terms | source |
|---|---|---|
| UAV-VisLoc drone images + metadata | GitHub README states **no licence**; only a citation request. Hosted on Google Drive / Baidu. The newer Zenodo record (30 flights) is **"Academic Research Use Only"**: no commercial use, **no redistribution and no derivative redistribution without written permission** (the Zenodo record is a different, larger release than the 11-site version we have; which one we hold is to confirm) | GitHub README, Zenodo 19603534 |
| UAV-VisLoc satellite maps | "taken from **Google Earth**, 0.3 m" (the paper): Google's imagery terms apply to the maps and to anything rendered from them | arXiv 2405.11936 |
| NUDT / Thermal-UAV (generator training) | unknown (not checked) | - |
| organiser's data | their terms | the challenge rules |

Three open questions, which I cannot answer from public sources:
1. **Do derived weights / ONNX count as redistribution of UAV-VisLoc?** No source says so either way. The Zenodo wording ("derivative redistribution") is the risky one if we hold that release.
2. **Does Apache-2.0 on the XoFTR code and the HF copy cover a fine-tune?** Apache-2.0 allows derivative works, with the licence text, a NOTICE and a statement of changes. The *weights'* own terms (KAIST, Google Drive copy) are not stated by the authors.
3. **Is giving the file to the organisers for evaluation "redistribution"?** Our profile header says "licence not settled: do not redistribute"; the teammate's Jetson README says "your own devices only". The challenge requires models/ to be handed over, so these two statements and the rules conflict. A short written answer from the organisers (are models/ files kept private and used only for scoring?) would settle the third question.

## 3. Fallback weights, and what we would lose
| candidate | licence | notes |
|---|---|---|
| **original XoFTR** (`xoftr_640.safetensors`) | Apache-2.0 (code + HF card); its training data KAIST / MegaDepth as above | already supported (`verify.xoftr.weights`); same network, so the TensorRT parts, ONNX, engines and the 3-part split work unchanged |
| **MatchAnything-ELoFTR** | **Apache-2.0** (its README, verified), code github.com/zju3dv/MatchAnything | weights are in HF `transformers` format and need a `transformers` commit newer than the releases; not wired; a different network (no XoFTR TensorRT split) |
| MINIMA-XoFTR / MINIMA-LoFTR | MINIMA repository Apache-2.0; "the weights' own licence not stated separately" (docs/MATCHERS.md) | present locally; MINIMA-XoFTR is the same network as XoFTR |

What we lose by falling back: **not measured at the pipeline level.** What exists: on the synthetic validation pairs the original XoFTR is clearly behind our recipe (val AUC@5 0.40 / 0.35 day / night
before fine-tuning, the 'verified right' rate 67 / 61 %, the only matcher with verified-but-wrong answers 1.4-1.5 %; docs/SYNTH_FINETUNE.md), and EXP-063 (fine-tune + CLAHE frames + top-10 together, so not attributable)
moved the ideaforge dev score from 37.7 % to 64.3 %. The number we need is one run of the R3 row with the original weights (`-c verify.xoftr.weights=weights/xoftr/xoftr_640.safetensors`), on the old map
and pan B, vs R3 92.9 / F2 83.7. That is a GPU job; I have not run it.

## Proposed DECLARATIONS.md lines (to be filled by the owner after the decision)
- XoFTR code: Apache-2.0 (Onder Tuzcuoglu et al.), vendored inference-only in `geoloc/verify/xoftr_net.py`; DINOv2 code + weights: Apache-2.0 (Meta).
- Fine-tuned XoFTR weights: derived from the original XoFTR weights (trained on KAIST and MegaDepth) and fine-tuned on pairs built from UAV-VisLoc (drone photos + Google Earth maps) rendered to pseudo-thermal. Licence: <owner's decision>.
- Public datasets used (freeze.py `--public-datasets`): UAV-VisLoc, Thermal-UAV, KAIST, MegaDepth (via the XoFTR weights).
