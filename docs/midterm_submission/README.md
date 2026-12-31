# Mid-term submission: evidence and declarations

This folder holds the small text parts of the mid-term submission (`7882_midterm_submission.zip`, kept outside git):

| file | what it is |
|---|---|
| `DECLARATIONS.md` | every public dataset and pretrained model used, with its licence, and whether it is part of the frozen solution |
| `evidence/ablation_study.csv` | ablation of the pipeline stages on the development set |
| `evidence/results.csv`, `evidence/summary.json`, `evidence/score.json` | per-image results and the score of the frozen solution on the development set |
| `evidence/runtime_profile.csv` | per-stage runtime on the Jetson |
| `evidence/reproduce.sh` | reproduces the evidence from the frozen files (needs the organiser kit, the map and the development set) |
| `evidence/failure_analysis.pdf` | failure analysis of the wrong and missing answers (0.9 MB) |

Not in git (too large, or not for the repository): the frozen image and solution tars, the models, the preprocess output.
The design note `7882_midterm_design_note.pdf` (7.7 MB) and `failure_analysis.pdf` are attached to the GitHub release
`midterm-submission`.

## Which commit was submitted

The submitted solution was built from commit **`037d017`** (tag `midterm-submission`; `code/BUILD_INFO.json` of the frozen
solution records `git_commit 037d017b24b29a19d27f3e31973ea72d38b16ae6`, `dirty: false`; sha256 of `solution.tar`
`d25d25f074f0c99159853dc441cca847173cdddb5632018b9059440d68f1e197`). That commit has `verify.early_exit_inliers: 30`
and `verify.polarity: adaptive`.

Two later commits came **after** the submission and are not part of it:

- `fd175de` (2026-11-09 16:53): neutral image names (`uavloc:serve`, `uavloc:preprocess-x86`), no team code in the repo;
- `a69b933` (2026-11-09 18:54): `verify.early_exit_inliers` 30 -> 40 in the serve config.

Everything on `main` after `037d017` should be read with that in mind: `configs/serve/r3.yaml` on `main` has early exit 40,
the submitted solution had 30.
