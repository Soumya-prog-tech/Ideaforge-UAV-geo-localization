"""A copy of a UAVLOC root whose code/config.yaml differs in a few keys (development comparisons only; never submitted).

    .venv/bin/python scripts/make_variant_root.py --root /tmp/uavloc/pan --name torch_ee50 --set verify.engine=torch --set verify.early_exit_inliers=50
    -> /tmp/uavloc/pan__torch_ee50   (code/ = a copy with the edited config.yaml; models, preprocess, map, dataset = links to the originals)

A key that config.yaml does not have (an optional switch whose default lives in the code, e.g. verify.xoftr_trt.tf32) is created with --add; --set refuses to invent one
and --add refuses to overwrite one, so a typo in either cannot silently do nothing:
    .venv/bin/python scripts/make_variant_root.py --root /tmp/uavloc/pan --name fp32notf32 --add verify.xoftr_trt.tf32=false

--code-only DIR writes just the edited code folder (no root, no links), e.g. for the Nano bundle:
    .venv/bin/python scripts/make_variant_root.py --root submission --code-only ~/nano_bundle/team/code_fp16 --set verify.engine=trt

Then:  scripts/serve_e2e.py --root /tmp/uavloc/pan__torch_ee50 --dataset submission/devset --out submission/runs/pan/e2e_torch_ee50 ...
Values are parsed as YAML (50, null, true, [8, 16], {a: 1}); keys are dotted paths into config.yaml. The edited keys are listed in VARIANT.txt.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml


def set_path(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            raise KeyError(f"{dotted}: no section {k!r} in config.yaml")
        d = d[k]
    if keys[-1] not in d:
        raise KeyError(f"{dotted}: no such key in config.yaml (refusing to invent one)")
    d[keys[-1]] = value


def add_path(cfg: dict, dotted: str, value) -> None:
    """Create a key that is absent from the config (its parent sections must exist; an existing key is refused: that is what --set is for)."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            raise KeyError(f"{dotted}: no section {k!r} in config.yaml")
        d = d[k]
    if keys[-1] in d:
        raise KeyError(f"{dotted}: already in config.yaml (value {d[keys[-1]]!r}): use --set to change it")
    d[keys[-1]] = value


def edit_config(code_dir: Path, sets, adds) -> None:
    """Rewrite code_dir/config.yaml with the --set / --add edits (the header comment lines are kept)."""
    path = code_dir / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    for kv in sets:
        k, _, v = kv.partition("=")
        set_path(cfg, k, yaml.safe_load(v))
    for kv in adds:
        k, _, v = kv.partition("=")
        add_path(cfg, k, yaml.safe_load(v))
    head = [ln for ln in path.read_text().splitlines() if ln.startswith("#")]
    path.write_text("\n".join(head) + "\n" + yaml.safe_dump(cfg, sort_keys=True, default_flow_style=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="a UAVLOC root (code/ inside), or with --code-only a folder that has code/")
    ap.add_argument("--name", help="variant name (the new root is <root>__<name>)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="change a key that config.yaml has")
    ap.add_argument("--add", action="append", default=[], metavar="KEY=VALUE", help="create a key that config.yaml does not have")
    ap.add_argument("--code-only", metavar="DIR", help="write only the edited code folder to DIR (no root, no links)")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.code_only:
        dst = Path(a.code_only)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree((root / "code").resolve(), dst)
        edit_config(dst, a.set, a.add)
        print(f"wrote {dst}: set {a.set} add {a.add}")
        return 0
    if not a.name:
        ap.error("--name is required (or use --code-only DIR)")
    dst = Path(f"{a.root.rstrip('/')}__{a.name}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    try:
        shutil.copytree((root / "code").resolve(), dst / "code")
        edit_config(dst / "code", a.set, a.add)
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)       # never leave a half-made root that a run would then start on (every image no_match)
        raise
    for name in ("models", "preprocess", "map", "dataset"):
        if (root / name).exists():
            os.symlink((root / name).resolve(), dst / name)
    (dst / "VARIANT.txt").write_text("\n".join(a.set + [f"+{x}" for x in a.add]) + "\n")
    print(f"wrote {dst}: set {a.set} add {a.add}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
