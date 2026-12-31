"""The competition serve path: one metadata row + one raw frame in, one answer out (docs/SUBMISSION_PLAN.md).

row.py      kit metadata row (strings from csv) -> the meta Series / camera dict / lens model the pipeline reads
gate.py     the saved confidence gate (scikit-learn pickle + sidecar) and the answer rule
locator.py  Locator.locate(row, image_path) -> Answer: frame prep, coarse, verify, gate, decide
"""
