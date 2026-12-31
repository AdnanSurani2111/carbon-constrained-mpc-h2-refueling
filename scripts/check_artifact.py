"""Check that the reproduction artifact is complete.

    python scripts/check_artifact.py             # inputs: data files and cached results
    python scripts/check_artifact.py --data-only # data files only (enough for --rerun)
    python scripts/check_artifact.py --tables    # also compare the regenerated LaTeX tables
                                                 # in paper/ with the reference checksums

Every file listed in MANIFEST.sha256 is checked for presence and SHA-256 checksum.
The script exits with status 1 and names each missing or altered file.
"""
from __future__ import annotations
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"
GROUPS = {"data": "input data (data/)",
          "results": "cached results (outputs/)",
          "tables": "reference LaTeX tables (paper/)"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    if p.suffix in (".tex", ".json", ".csv", ".md", ".txt"):
        # text files: hash independently of the platform's line endings (CRLF on Windows)
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        return h.hexdigest()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_manifest():
    if not MANIFEST.exists():
        sys.exit(f"MANIFEST.sha256 not found in {ROOT}. The artifact is incomplete.")
    rows = []
    for line in MANIFEST.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        group, digest, rel = line.split(maxsplit=2)
        rows.append((group, digest, rel))
    return rows


def check(groups, quiet=False):
    rows = [r for r in read_manifest() if r[0] in groups]
    bad = {g: [] for g in groups}
    for group, digest, rel in rows:
        p = ROOT / rel
        if not p.exists():
            bad[group].append(f"missing  {rel}")
        elif sha256(p) != digest:
            bad[group].append(f"changed  {rel}")
    ok = True
    for g in groups:
        n = sum(1 for r in rows if r[0] == g)
        if bad[g]:
            ok = False
            print(f"[FAIL] {GROUPS[g]}: {len(bad[g])} of {n} files missing or changed")
            for m in bad[g][:20]:
                print("       " + m)
            if len(bad[g]) > 20:
                print(f"       ... and {len(bad[g]) - 20} more")
        elif not quiet:
            print(f"[ OK ] {GROUPS[g]}: {n} files present, checksums match")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--tables", action="store_true")
    a = ap.parse_args()
    groups = ["data"] if a.data_only else ["data", "results"]
    if a.tables:
        groups.append("tables")
    ok = check(groups)
    if not ok:
        if "data" in groups and not check(["data"], quiet=True):
            print("\nThe input data are needed for every step. See data/README.md for the sources, "
                  "the expected file names and columns, and the checksums.")
        if "results" in groups and not check(["results"], quiet=True):
            print("\nWithout the cached results, 'python reproduce.py' cannot regenerate the tables. "
                  "Unpack the complete archive, or recompute with 'python reproduce.py --rerun' "
                  "(several days on two cores, see docs/REPRODUCIBILITY.md).")
        if "tables" in groups and not check(["tables"], quiet=True):
            print("\nA regenerated table differs from the version used in the article.")
        sys.exit(1)


if __name__ == "__main__":
    main()
