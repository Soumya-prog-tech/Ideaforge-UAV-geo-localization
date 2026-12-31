"""Static import closure of the serve entry points (submission plan, stage S1).

    .venv/bin/python scripts/import_closure.py [--entry geoloc.serve.locator ...] [--tree]

Parses every module with `ast` (lazy imports inside functions included) and follows `import geoloc...` /
`from geoloc... import ...` edges. Prints the modules reachable from the entries, their line counts, and the third-party
top-level packages they import. scripts/build_submission.py uses closure() to check its whitelist: a module reachable
but not whitelisted, or whitelisted but unreachable, is an error, so the copied package is exactly what the serve path needs.
"""

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = "geoloc"
STDLIB = set(sys.stdlib_module_names)


def module_file(name: str) -> Path | None:
    p = ROOT.joinpath(*name.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    if (p / "__init__.py").exists():
        return p / "__init__.py"
    return None


def imports_of(path: Path, mod: str):
    """(internal module names, third-party top-level names) imported anywhere in the file."""
    tree = ast.parse(path.read_text())
    internal, external = set(), set()
    pkg = mod if path.name == "__init__.py" else mod.rpartition(".")[0]
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:                                   # relative import
                parts = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                base = ".".join(parts + ([node.module] if node.module else []))
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        for n in names:
            top = n.split(".")[0]
            if top == PKG:
                if module_file(n):
                    internal.add(n)
            elif top and top not in STDLIB:
                external.add(top)
    return internal, external


def closure(entries):
    seen, ext, todo = {}, {}, list(entries)
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        f = module_file(m)
        if f is None:
            raise SystemExit(f"entry {m}: no such module")
        seen[m] = f
        internal, external = imports_of(f, m)
        for e in external:
            ext.setdefault(e, set()).add(m)
        # importing a.b.c imports the packages a and a.b first
        for n in internal:
            parts = n.split(".")
            todo += [".".join(parts[:i]) for i in range(1, len(parts) + 1) if module_file(".".join(parts[:i]))]
    return seen, ext


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entry", nargs="+", default=["geoloc.serve.locator", "geoloc.serve.gate", "geoloc.accel.trt_dinov2",
                                                   "geoloc.verify.matchers", "geoloc.pipeline"])
    ap.add_argument("--tree", action="store_true", help="also print which module pulls each third-party package")
    a = ap.parse_args(argv)
    seen, ext = closure(a.entry)
    tot = 0
    for m in sorted(seen):
        n = len(seen[m].read_text().splitlines())
        tot += n
        print(f"{n:6d}  {m}")
    print(f"{tot:6d}  total in {len(seen)} modules")
    print("third-party:", ", ".join(sorted(ext)))
    if a.tree:
        for e in sorted(ext):
            print(f"  {e}: {', '.join(sorted(ext[e]))}")


if __name__ == "__main__":
    main()
