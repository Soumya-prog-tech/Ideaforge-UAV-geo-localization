"""bench: the benchmark of the SHIPPED serve path (docs/BENCHMARK.md).

    uv run bench run experiments/final.yaml --frames dev [--smoke]
    uv run bench ui [REF] [--frame NAME] [--vs REF2]

cli.py, __main__.py   the `bench` command: run, config, sync, table, ui
core/      experiment.py  experiment + dataset files, the resolved config (configs/serve/r3.yaml + changes), frame sets
           check.py       pre-flight (bench run --check)
           runner.py      start-up and the serve loop of geoloc.serve.server, outputs
           ids.py         run_id, git owner / commit
           refs.py        short run references: dd6fc0, final, final~1, latest, #3 (and tab completion)
           table.py       the committed rows as a table, results/all.csv, bench table
           replay.py      one frame of a run again on this machine's GPU (the frame page)
metrics/   score.py       official sigma scoring (geoloc.eval.score)
           frames.py      per-frame table: answers, scores, where the truth was among the candidates
           columns.py     the 52 columns of the results row, one line of definition each (pure Python)
           row.py         builds the row
analysis/  the maths behind the app's pages, no Streamlit (one line per module: bench/analysis/__init__.py)
           causes.py summary.py funnel.py gate.py cutoff.py bootstrap.py flips.py compare.py rows.py altitude.py positions.py
           candidates.py flights.py timing.py
sharing/   hub.py         run bundles on Hugging Face, bench sync
           ci_check.py    the pull-request checks (runs on a bare python3: nothing heavy is imported at package level, PyYAML optional)
ui/        app.py         bench ui: the Streamlit app; pages/ (leaderboard, trends, run, frame, compare: one render() each)
           data.py        loading and caching: rows, bundles, datasets
           plots.py       the plotly charts      images.py   frames, overlay, map crops, basemap
           theme.py       colours, CSS           widgets.py  sidebar filters, cards, tables, navigation
           launch.py      start or reuse the app and open a page (bench ui, bench table --open)

This file and the __init__.py of core/, metrics/, analysis/ and sharing/ import nothing: bench.sharing.ci_check must run without numpy.
"""
