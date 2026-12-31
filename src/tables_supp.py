"""Supplementary versions of generated tables.

Run after tables_main.py, tables_v18.py and tables_indicators.py (last table step).  Each table is
copied to paper/S_<name>.tex with a supplementary label, and references to the
main text are rewritten with the \\Mref macro of the Supplementary Material
(numbers taken from the compiled main text, see make_crossrefs.py in the LaTeX folder).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
PAP = Path(__file__).resolve().parents[1] / "paper"

TABLES = (("tab_loyo.tex", "tab:S_loyo"), ("tab_loyopairs.tex", "tab:S_pairs"),
          ("tab_coverage.tex", "tab:S_coverage"), ("tab_tiebreak.tex", "tab:S_tiebreak"),
          ("tab_event.tex", "tab:S_event"),  # S_tab_sens.tex is written by tables_v18.py
          ("tab_regimes.tex", "tab:S_regimes"), ("tab_tiebreak_main.tex", "tab:S_tiebreakmain"),
          ("tab_event_main.tex", "tab:S_eventmain"), ("tab_carbonforms.tex", "tab:S_carbonforms"))


def to_supp(s: str, label: str) -> str:
    s = re.sub(r"\\label\{[^}]*\}", r"\\label{" + label + "}", s, count=1)
    s = re.sub(r"Eq\.~\\eqref\{([^}]*)\}", r"Eq.~(\\Mref{\1}) of the main text", s)
    s = re.sub(r"~\\eqref\{([^}]*)\}", r" (Eq.~(\\Mref{\1}) of the main text)", s)
    s = re.sub(r"Section~\\ref\{([^}]*)\}", r"main-text Section~\\Mref{\1}", s)
    s = re.sub(r"Table~\\ref\{([^}]*)\}", r"main-text Table~\\Mref{\1}", s)
    return s


def main():
    n = 0
    for f, lab in TABLES:
        src = PAP / f
        if not src.exists():
            print(f"skipped {f}: not generated")
            continue
        (PAP / ("S_" + f)).write_text(to_supp(src.read_text(), lab), newline="\n")
        n += 1
    print(f"{n} supplementary tables written")
    # Last table step: apply the common term and caption clean-up to every table, including
    # those written after tables_v18.py (RMR-MPC tables and the indicator table).
    from tables_v18 import harmonise_terms, caption_punctuation
    harmonise_terms()
    caption_punctuation()
    # Then label the proposed methods, bold their best values and explain both in the captions.
    from table_style import style_all
    style_all()


if __name__ == "__main__":
    main()
