"""Write MANIFEST.sha256 (maintainer tool, run before a release).

Groups: data (inputs), results (cached outputs consumed by the analysis and table
scripts) and tables (the LaTeX tables used in the article).
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_artifact import ROOT, MANIFEST, sha256   # noqa: E402
from release_files import data_files, result_files, table_files   # noqa: E402


def main():
    lines = ["# group  sha256  path   (written by scripts/make_manifest.py)"]
    for group, files in (("data", data_files()), ("results", result_files()), ("tables", table_files())):
        for rel in files:
            lines.append(f"{group} {sha256(ROOT / rel)} {rel}")
    MANIFEST.write_text("\n".join(lines) + "\n", newline="\n")
    print(f"wrote {MANIFEST.name}: {len(lines) - 1} files")


if __name__ == "__main__":
    main()
