# submission/

The reviewable, text-only part of the competition submission. The binaries and everything derived from the organisers' data are generated and are not in git.
`MANIFEST.md` says which commit this was built from and lists every part that is missing from git (path, size, sha256, how it is produced).

## In git

| folder / file | what it is |
|---|---|
| `code/` | The package the harness mounts as `/data/code`: `run` (`run serve` is the online entry point), `preprocess` (the offline entry point), `config.yaml` (the resolved serve config, `configs/serve/r3.yaml`) and the 64 `geoloc` modules reachable from the serve and preprocess entry points (nothing else of the repo). Built by `scripts/build_submission.py build` from the commit named in `MANIFEST.md`; rebuild it, do not edit it. |
| `image/` | The build context of the team image: `Dockerfile`, `requirements.txt`, `.dockerignore`. It contains the environment only; code, models and preprocessing output are mounted by the harness. |
| `MANIFEST.md` | Commit, hashes of the committed folders, the resolved serve config, and the table of the parts that are not in git. |
| `models_manifest.json` | sha256 and size of every file of the `models/` folder it describes (written by `scripts/build_models.py`). |

## Not in git, and why

| part | why | how to get it |
|---|---|---|
| `models/` (ONNX files, checkpoints, gate, query transform, timing caches) | size (hundreds of MB), and the licence of the fine-tuned XoFTR weights (`xoftr.ckpt` and the ONNX files derived from it) is not settled, so they must not be redistributed | `python scripts/build_models.py --gate <gate.joblib> [--timing-cache <file>] --out submission/models` (needs the weights below) |
| `models/xoftr.ckpt` source and the DINOv2 weights | external weights | `python scripts/download_weights.py` for the XoFTR fine-tune (private repo, needs read access); the DINOv2 ViT-S/14 + registers weights come from the torch hub cache |
| `models/gate.joblib` | fitted on Thermal-UAV with the image's scikit-learn 1.7.2; the shipped gate is not fitted yet (the models/ described in `MANIFEST.md` carries a test-only gate) | `python scripts/fit_serve_gate.py ...`, see `docs/RUN_TRT_CFOG.md` section 10 |
| TensorRT engines, timing caches | tied to the GPU and TensorRT version; the serve start-up builds the engines from the ONNX files on the target device | nothing to prepare; caches: `docs/RUN_NANO.md` |
| `preprocess/` | derived from the organisers' map (feature store, grey map), gigabytes | `code/preprocess` (no arguments) with the map mounted: the harness runs it inside the time budget; a development build: see below |
| `runs/`, `devset/`, `models_in/`, `models_testonly/` | local runs, development data, intermediate gates | not needed to review |

## Rebuild and check

```bash
python scripts/build_submission.py build --out submission        # code/ and image/ from this commit; scans the result with the deny-list
python scripts/build_submission.py check submission/code submission/image
python scripts/make_submission_manifest.py --models submission/models [--preprocess LABEL=PATH ...]   # MANIFEST.md, models_manifest.json
```
`image/Dockerfile` copies the kit's own `gpu_check.py`, which is taken from the organisers' kit at build time and is not stored in git: put it next to the Dockerfile
(`team_kit/starter/gpu_check.py`, `build_submission.py build` does that when the kit is in `team_kit/`) before building the image with `team_kit/base/build.sh`.

Run the serve path on a development set without Docker (`docs/RUNBOOK_X86.md`, `scripts/serve_e2e.py`), or with the harness (`team_kit/harness/evaluate.py`),
with `models/` and `preprocess/` laid out as in `MANIFEST.md`.
