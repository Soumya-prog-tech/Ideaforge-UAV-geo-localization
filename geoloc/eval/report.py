"""Grouped evaluation report: tables (markdown), metrics.json, per-image CSV, error CDFs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoloc.eval.score import (answer_everything_rows, has_all_coordinates, oracle_rows,
                               summarize)

def table_cols(scoring: dict) -> list[tuple[str, str, str]]:
    """(metrics key, column header, format) for the report tables; edges follow the config."""
    edges = [b["max_error_m"] for b in scoring["bins"]]
    return ([("n", "n", "{:d}"), ("answered", "answered", "{:d}"),
             ("answer_rate", "answer rate", "{:.1%}"), ("total_score", "total", "{:+.0f}"),
             ("mean_score", "mean/img", "{:+.2f}"),
             ("accuracy_answered", f"acc<{edges[0]:g} (ans)", "{:.1%}")]
            + [(f"within_{e:g}m", f"<{e:g} m", "{:.1%}") for e in edges]
            + [(f"error_p{q}_m", f"p{q} m", "{:.0f}") for q in (50, 75, 90)])


def agl_band(agl, bands: list[dict]) -> np.ndarray:
    """Band name for each AGL ([min_m, max_m)); 'out_of_bands' if none applies."""
    agl = np.asarray(agl, float)
    out = np.full(agl.shape, "out_of_bands", dtype=object)
    for b in bands:
        out[(agl >= b["min_m"]) & (agl < b["max_m"])] = b["name"]
    return out


def large_map_sites(splits: dict) -> list[str]:
    """Sites of the large-map region groups (03, 04, 08, 09, 11)."""
    return sorted(s for g in splits["large_map_groups"] for s in splits["region_groups"][g])


def _fmt(v, f):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f.format(int(v)) if "d" in f else f.format(v)


def md_table(rows: list[tuple[str, dict]], first_col: str, scoring: dict) -> str:
    """Markdown table: one row per (label, metrics dict)."""
    cols = table_cols(scoring)
    head = "| " + " | ".join([first_col] + [h for _, h, _ in cols]) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines = [head, sep]
    for label, m in rows:
        lines.append("| " + " | ".join([label] + [_fmt(m.get(k), f) for k, _, f in cols]) + " |")
    return "\n".join(lines)


def grouped_metrics(rows: pd.DataFrame, group_by: list[str], large_sites: list[str],
                    scoring: dict) -> dict:
    """{'overall': {...}, 'large_maps': {...}, '<column>': {value: {...}}}."""
    out = {"overall": summarize(rows, scoring),
           "large_maps": summarize(rows[rows.site.isin(large_sites)], scoring)}
    for col in group_by:
        out[col] = {str(k): summarize(g, scoring) for k, g in rows.groupby(col, sort=True)}
    return out


def reference_metrics(rows: pd.DataFrame, scoring: dict) -> dict:
    """Oracle and answer-everything rows on the same images (None if coordinates missing)."""
    if not has_all_coordinates(rows):
        return {"oracle": None, "answer_everything": None}
    return {"oracle": summarize(oracle_rows(rows, scoring), scoring),
            "answer_everything": summarize(answer_everything_rows(rows, scoring), scoring)}


def cdf_plot(rows: pd.DataFrame, col: str | None, path: Path, title: str, scoring: dict):
    """Error CDF (rows with a predicted location, answered or not), one line per group."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    groups = [("all", rows)] if col is None else list(rows.groupby(col, sort=True))
    plotted = False
    for name, g in groups:
        e = np.sort(g.error_m.dropna().to_numpy())
        if len(e):
            ax.step(np.maximum(e, 1.0), np.arange(1, len(e) + 1) / len(g), where="post",
                    label=f"{name} (n={len(g)})")
            plotted = True
    for b in scoring["bins"]:
        ax.axvline(b["max_error_m"], color="grey", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(1, 2e4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("error (m), log scale")
    ax.set_ylabel("fraction of images (no location = never reached)")
    ax.set_title(title)
    if plotted:
        ax.legend(fontsize=8, loc="upper left")
    else:
        ax.text(0.5, 0.5, "no predicted locations", transform=ax.transAxes, ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def write_report(out_dir: Path, rows: pd.DataFrame, header: dict, group_by: list[str],
                 large_sites: list[str], scoring: dict, recall: pd.DataFrame | None = None):
    """Write report.md, metrics.json, per_image.csv and cdf_*.png to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = grouped_metrics(rows, group_by, large_sites, scoring)
    refs = reference_metrics(rows, scoring)

    md = [f"# Evaluation: {header['run_name']}", ""]
    md += [f"- **{k}**: {v}" for k, v in header.items() if k != "run_name"]
    md += ["", "## Overall", ""]
    ov = [("this run", groups["overall"])]
    for k, label in (("oracle", "oracle (answer iff it earns points)"),
                     ("answer_everything", "answer everything")):
        if refs[k] is not None:
            ov.append((label, refs[k]))
    md.append(md_table(ov, "rows", scoring))
    if refs["oracle"] is None:
        md.append("\n_Reference rows skipped: some rows have no coordinates._")
    md += ["", f"## Large maps ({', '.join(large_sites)})", "",
           md_table([("large maps", groups["large_maps"])], "subset", scoring)]
    for col in group_by:
        md += ["", f"## By {col}", "", md_table(list(groups[col].items()), col, scoring)]
    if recall is not None:
        md += ["", "## Candidates: Recall@K", "", "| K | " + " | ".join(recall.columns) + " |",
               "|" + "---|" * (len(recall.columns) + 1)]
        md += [f"| {k} | " + " | ".join(f"{v:.1%}" for v in r) + " |"
               for k, r in recall.iterrows()]
    md += ["", "Plots: " + ", ".join(f"`cdf_{c}.png`" for c in ["overall"] + group_by), ""]
    (out_dir / "report.md").write_text("\n".join(md))

    metrics = {"header": header, "groups": groups, "reference": refs,
               "recall_at_k": None if recall is None else recall.to_dict()}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    rows.to_csv(out_dir / "per_image.csv", index=False)
    cdf_plot(rows, None, out_dir / "cdf_overall.png", f"{header['run_name']}: overall", scoring)
    for col in group_by:
        cdf_plot(rows, col, out_dir / f"cdf_{col}.png", f"{header['run_name']}: by {col}", scoring)
