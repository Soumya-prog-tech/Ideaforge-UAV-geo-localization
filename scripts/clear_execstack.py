"""Clear the "executable stack" flag of shared libraries (laptop development environments only; never run inside the container image).

    python scripts/clear_execstack.py [--dry-run] FILE_OR_DIR ...

Why: glibc >= 2.41 refuses to dlopen a shared object whose PT_GNU_STACK program header asks for an executable stack ("cannot enable executable
stack as shared object requires"). The TensorRT 10.3 wheel's libnvinfer_builder_resource.so.10.3.0 carries that flag (it does not need the
executable stack), so on such a machine `trt.Builder` fails. Clearing the PF_X bit of PT_GNU_STACK fixes it.

What it does, per 64-bit little-endian ELF file that has the flag (files without it are left alone, so running it twice changes nothing):
  * the original is kept once as FILE.orig (an existing .orig is never overwritten);
  * the patched copy is written to FILE.tmp and moved over FILE with os.replace: FILE becomes a NEW file. uv installs libraries as hard links into its
    cache, so editing in place would change the cached copy (and every other environment that links it); replacing breaks the link instead.
The Jetson uses JetPack's own TensorRT, which does not have this problem.
"""

import argparse
import os
import shutil
import struct
import sys
from pathlib import Path

PT_GNU_STACK = 0x6474E551
PF_X = 1


def find_flagged(data: bytes) -> list[int]:
    """Offsets of the p_flags fields of PT_GNU_STACK headers that have PF_X (empty: not a 64-bit LE ELF, or nothing to clear)."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    phoff = struct.unpack_from("<Q", data, 0x20)[0]
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    out = []
    for i in range(phnum):
        o = phoff + i * phentsize
        if o + 8 > len(data):
            break
        t, f = struct.unpack_from("<II", data, o)
        if t == PT_GNU_STACK and f & PF_X:
            out.append(o + 4)
    return out


def clear(path: Path, dry_run: bool = False) -> bool:
    """True when the file had the flag (and, unless dry_run, was replaced by a cleared copy)."""
    data = bytearray(path.read_bytes())
    spots = find_flagged(bytes(data))
    if not spots:
        return False
    if dry_run:
        return True
    orig = path.with_name(path.name + ".orig")
    if not orig.exists():
        shutil.copy2(path, orig)
    for o in spots:
        f = struct.unpack_from("<I", data, o)[0]
        struct.pack_into("<I", data, o, f & ~PF_X)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(bytes(data))
    shutil.copymode(path, tmp)
    os.replace(tmp, path)
    return True


def candidates(args: list[str]):
    for a in args:
        p = Path(a)
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file() and ".so" in q.name and not q.name.endswith((".orig", ".tmp")))
        yield from files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    n = 0
    for f in candidates(a.paths):
        if clear(f, a.dry_run):
            n += 1
            print(("would clear" if a.dry_run else "cleared") + f" the executable-stack flag: {f}")
    print(f"{n} file(s) {'would be ' if a.dry_run else ''}changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
