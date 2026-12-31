# Declarations: public datasets, pretrained models and synthetic data

This file lists every third-party dataset and pretrained model we used while developing,
training and evaluating our thermal-to-satellite geo-localisation pipeline, with its licence.
The column **In submission** says whether the item (or something trained from it) is part of
the frozen solution (`frozen/solution.tar`), or was only used for experiments.

The dataset list matches the `public_datasets` field recorded in `frozen/freeze.json`.
The organisers' development data (UAV frames and map) is used only for development and
evaluation, as the rules allow, and is not included in the submission.

## 1. Public datasets

| Dataset | What it is | How we used it | In submission | Licence / terms | Source |
| --- | --- | --- | --- | --- | --- |
| **Thermal-UAV** (NUDT) | 11,890 LWIR drone frames (DJI Matrice 4T, Changsha) aligned with 0.26 m satellite imagery and surface models | Thermal appearance modelling, RGB-thermal pairs for the pseudo-LWIR generator, offline benchmarking, and the training runs of the confidence gate | Indirectly: gate and generator were trained with it | Academic research use, as stated by the authors | [arXiv 2604.03120](https://arxiv.org/abs/2604.03120) |
| **CART** (Caltech Aerial RGB-Thermal) | 817 synchronised aerial RGB-thermal pairs (forests, lakes, deserts) | Extra terrain diversity for the pseudo-LWIR generator | Indirectly (generator) | Academic research use, per the dataset page | Caltech Data repository (CART dataset record) |
| **IR-500K** (collection) | 500,000 infrared images and 70,000 visible-infrared pairs assembled from public datasets | Source of the paired subsets below for synthetic thermal generation | Indirectly (generator) | Research use; each constituent dataset keeps its own licence | [IEEE DataPort, DOI 10.21227/j2e6-1246](https://ieee-dataport.org/documents/ir-500k), [arXiv 2503.19012](https://arxiv.org/abs/2503.19012) |
| ↳ DroneVehicle | 56,878 aerial visible and infrared images | Via IR-500K, synthetic thermal generation | Indirectly (generator) | Academic research benchmark | via IR-500K |
| ↳ DUT-VTUAV | Paired 1080p RGB-thermal video frames; 4,428 pairs selected | Via IR-500K, synthetic training data | Indirectly (generator) | Non-commercial research use | via IR-500K |
| ↳ AVIID | Day and night dual-light drone imagery; 1,011 pairs used | Via IR-500K, cross-modal training | Indirectly (generator) | Academic research use | via IR-500K |
| **Sentinel-2 L2A** | 10–60 m multispectral surface reflectance | NIR, NDVI and NDWI bands as auxiliary inputs for EO-to-thermal translation experiments | No | Copernicus Sentinel data terms (free and open) | Copernicus Data Space |
| **UAV-VisLoc** (2024) | 6,742 UAV images and 11 optical satellite maps (China) | Satellite tiles rendered to pseudo-thermal crops: synthetic pairs for fitting the query transform W and fine-tuning XoFTR | Indirectly (W, fine-tuned XoFTR) | Open benchmark, as stated by the authors | [arXiv 2405.11936](https://arxiv.org/abs/2405.11936) |
| **Boson night-time thermal** | UAV thermal frames (FLIR Boson) matched to satellite tiles | Early baseline exploration and homography tests | No | Non-commercial research / educational use | Hugging Face dataset page |
| **ETH MultiPoint** | Cross-spectral optical and thermal aerial imagery, 10 flight paths | Test split (4,391 frames) for cross-spectral registration experiments | No | Research use, per the dataset page | ETH ASL datasets page |

## 2. Pretrained models

### Used in the submitted solution

| Model | Role in the pipeline | Licence | Source |
| --- | --- | --- | --- |
| **DINOv2 ViT-S/14 with registers** (`dinov2_vits14_reg4_pretrain`) | Frozen backbone; dense feature grids for the coarse search (map features in preprocess, query features at serve time) | Apache-2.0 (code and weights) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |
| **XoFTR** (fine-tuned by us) | Cross-modal matcher in candidate verification, run with TensorRT | Code: Apache-2.0. The authors' pretrained weights carry no separate licence statement. Our fine-tuned weights are a derivative of those weights, trained on our synthetic pairs, and are included in `solution.tar` | [OnderT/XoFTR](https://github.com/OnderT/XoFTR), [arXiv 2404.09692](https://arxiv.org/abs/2404.09692) |

The XoFTR authors' METU-VisTIR dataset (CC BY-NC-SA 4.0) was **not** used.

### Evaluated only (not in the submission)

| Model | What we tested | Licence |
| --- | --- | --- |
| LoFTR, EfficientLoFTR | Semi-dense matchers, baseline and runtime comparison | Apache-2.0 |
| SuperPoint + LightGlue | Sparse baseline for verification | SuperPoint weights: non-commercial research only. LightGlue: Apache-2.0 |
| MINIMA (XoFTR, LoFTR, ELoFTR, LightGlue, RoMA variants) | Modality-invariant matchers in the cross-modal benchmark | Academic research, per the authors ([arXiv 2412.19412](https://arxiv.org/abs/2412.19412)) |
| MatchAnything (ELoFTR variant) | Candidate universal cross-modal matcher | Research checkpoint, per the authors ([arXiv 2501.07556](https://arxiv.org/abs/2501.07556)) |
| UASTHN | Deep homography as direct localiser and as a second-opinion verifier | Research code, per the authors ([arXiv 2502.01035](https://arxiv.org/abs/2502.01035)) |
| TabPFN | Confidence-gate benchmark; boosted trees were shipped instead | Code Apache-2.0; TabPFN-2.5+ weights have separate non-commercial terms |

## 3. Models and data we made

| Item | How it was made | In submission |
| --- | --- | --- |
| Pseudo-LWIR generator (U-Net with DINOv2-B features) | Trained on the paired RGB-thermal data above (Thermal-UAV, CART, IR-500K subsets) | No; used offline to make training data |
| Synthetic satellite / pseudo-thermal pairs (36k for XoFTR, 5k crops for W) | Generator applied to UAV-VisLoc satellite tiles, cropped with the competition camera model | No; used for training |
| Query transform W | Fitted on the synthetic crops with a placement loss | Yes (`models/query_transform/`) |
| Confidence gate (gradient-boosted trees + isotonic calibration) | Trained on Thermal-UAV runs of our pipeline; no development-set frames used | Yes (`models/gate.*`) |
