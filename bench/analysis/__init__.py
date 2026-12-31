"""bench.analysis: the maths behind the app's pages, on plain tables (a run's per_image.parquet enriched by causes.enrich, or the results
rows). No Streamlit or Plotly: every function is tested without the app (tests/bench/test_bench_analysis.py).

causes.py      one cause and one outcome per frame, the lost points, the frame lists and their orders
summary.py     a run's score cards: accuracy, answered, wrong, within 1 sigma, what the gate gives away, times
funnel.py      the pipeline funnel and its two "most inliers = truth" denominators, per-band tables, coarse ranks and margins
gate.py        the gate: score against share answered, frames without a position, AUC, reliability, P(earns points), signals
cutoff.py      the gate's confidence cut-off (where expected points cross 0) and the what-if (from the gate's own decisions)
bootstrap.py   95 % intervals of a run's score and of a paired change
flips.py       two runs frame by frame: outcome classes, the flip matrix, the points per kind of flip
compare.py     whether two runs compare (frame fingerprint), side-by-side metrics, bands, config differences
rows.py        choosing results rows: filters, baseline, compare's default B, best for the time, best so far
altitude.py    altitude bands and bins, GSD, sigma curves
positions.py   UTM positions of the truth and the answers, east / north error offsets per band / map patch / heading
candidates.py  one frame's candidate table, the chosen and truth candidates, the map crop's size
flights.py     flight order (capture time, else groups by place) and camera attitude (tilt, heading sector)
timing.py      stage seconds (per_image.parquet or run.log), the slowest frames, peak GPU memory

Nothing is imported here.
"""
