# Mid-term design note

`midterm_report.tex` (+ `overview_fig.tex`, `coarse_fig.tex`, `verify_fig.tex`, `figures/`) compiles with pdflatex (run twice).
`midterm_report.pdf` is the compiled version: 12 pages = title/contents + about 9.5 counted pages + references.

## What changed against the 14-page draft
- **Describes what ships now:** XoFTR TensorRT fp32 (not fp16), early exit N=30 (not 40), polarity `both` (not adaptive),
  29 s budget, timing caches, Thermal-UAV gate (not "trained on our frames"), scene order = largest valid area, any number of patches.
- **Flowcharts:** new system overview (Fig. 1); verification redrawn (PnP refine, early exit, budget, correct 3C plausibility rules);
  coarse figure: removed the wrong "32/64 m levels" note, PCA arrow now goes to the PCA box; Fig. 2 input GSD label 0.1-0.2 -> 0.6-5 m/px.
- **New figure** `figures/fig_edge.png` (`scripts/fig_edge.py`): per-candidate engine times, early-exit sweep, pan end-to-end.
- **New tables:** gate TU/OOF/+V per map; failure outcomes by altitude (pan, final config); Orin table (Nano sim. measured, NX = TBD).
- **Removed:** generator progress, PnP-by-altitude, verification funnel, rejected-options, stage-wise bars, design-evolution figures
  (their key numbers are in the text); unused references; TODO URLs; internal IDs; the per-person figure folder name.

## Sources of the numbers (measured, laptop RTX 4060 unless stated)
pan e2e torch/fp32/fp16/adaptive and final (serve_e2e.py, 377 dev frames); TU early-exit sweep (logs/pick_early_exit.log);
gate (logs/gate_tu_check.log); TRT equivalence + precision study (xoftr_trt_equiv, 20-frame stress subset);
Nano mode-3 runs (RUN_NANO section 9: pan20_fp32_a/b, cache runs). Everything else is unchanged from the draft.

## Still open (marked TBD or to re-check)
- NX 15 W numbers (Table "Measured on the target class of device").
- W_syn is described as deployed: the shipped config must actually switch to it, and the gate must be rechecked with it.
- The Nano engine-build memory fix is described as "being validated".
- Author line is a placeholder: keep it anonymous (team ID only).
