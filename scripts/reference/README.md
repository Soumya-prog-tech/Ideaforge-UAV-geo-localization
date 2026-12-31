# Reference-data analysis (organiser sample, `data/reference`)

One-off analysis scripts behind `outputs/reference/reference_report.md`. Run from the repo root with
`PYTHONPATH=. python scripts/reference/<script>.py`. Intermediate files go to `outputs/reference/work/`
(git-ignored with the rest of `outputs/`). The report itself was written by hand from these outputs.

| script | what it does | produced |
|---|---|---|
| `ref_q.py` | inventory of the 500 queries: metadata table, PNG mode/dtype, raw value statistics | prints only (report section 2) |
| `ref_ang.py` | altitude, attitude, GSD, footprint and sigma_v statistics from `metadata.csv` | prints only (sections 2, 6) |
| `ref_map.py` | map bands, 16x-decimated read, band statistics, query footprint vs map bounds | `outputs/reference/work/map_dec16.npy` (section 3) |
| `ref_dry.py` | dry run of the map-prep target grid and WarpedVRT read on the reference map, no store written | prints only (section 6) |
| `ref_fig.py` | per-frame raw statistics and the figures; needs `ref_map.py` first | `outputs/reference/{map_overview,queries_contact,query_hists,ref_vs_thermaluav}.png`, `work/ref_S.json`, `work/ref_meta_stats.parquet` |
| `ref_more.py` | flight-group heuristics, prior check, mismatch numbers; needs `ref_fig.py` first | `outputs/reference/summary.json` (sections 4-6, 8) |
