"""Load-time names for per-frame tables written before a rename (docs/RENAMES.md).

Run folders keep the column names they were written with (outputs/runs/<run_id>/per_image.parquet, the Hugging Face copies). Code reads
the current names; `upgrade(df)` renames a table's old columns to them, so an analysis of an old run sees the same columns as a new one.
A column already present under its new name is left alone (never overwritten).

No gate reads any of these columns (base gate, gate2, V7: checked 2026-11-30), so gate decisions do not depend on this map.
This file and docs/RENAMES.md are the only places allowed to name the old names (tests/test_no_old_names.py).
"""

import pandas as pd

# photo view -> render match (2026-11-30): the verify signals with and without the frame table's sig_ prefix
RENAMED = {
    "v_photo_view": "v_render_match",
    "v_pv_mode": "v_render_match_mode",
    "v_pv_ran": "v_render_match_ran",
}
RENAMED.update({f"sig_{a}": f"sig_{b}" for a, b in list(RENAMED.items())})


def upgrade(df: pd.DataFrame) -> pd.DataFrame:
    """The table with every old column renamed to its current name (a new frame; the input is not changed)."""
    ren = {a: b for a, b in RENAMED.items() if a in df.columns and b not in df.columns}
    return df.rename(columns=ren) if ren else df
