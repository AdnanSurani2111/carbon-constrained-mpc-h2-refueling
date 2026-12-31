"""Mark the proposed methods in the generated LaTeX tables.

Last table step, called at the end of tables_supp.py (after the term and caption clean-up), so
that it sees every table in paper/, including the supplementary copies.

The paper proposes two controllers: the conformal-reserve MPC (CR-MPC, evaluated in every
experiment) and its period-aware extension, the multi-resolution planner (RMR-MPC).  For each
table that evaluates one of them:

* the row (or column head) of the proposed controller is labeled "(proposed)".  Only the
  controller that the text treats as the proposed one in that regime is labeled (with the
  minimum load: CR-MPC with the MILP planner); other CR-MPC variants keep their names and the
  caption says that they are variants of the proposed method;
* the caption says which proposed method the table evaluates, which rows are baselines, which
  are variants and which are reference benchmarks (perfect forecasts or perfect information);
* a value of the proposed controller is set in bold when it is at least as good as the value of
  every baseline in the same column (or in the same row, for tables with one column per
  controller).  Values are compared as printed, so equal printed values are ties; a tied
  baseline value is set in bold too.  Variants and reference benchmarks are not compared.
  Where the proposed controller is not best, nothing is bold;
* in paired comparisons of the proposed controller with a baseline, a mean difference is set in
  bold when its sign favors the proposed controller and, in tables that report a Wilcoxon
  signed-rank p-value, that p-value is below 0.05.  Intervals, win counts and p-values are
  never bold.

No number is changed: only labels, \\textbf{...} and caption sentences are added.  A table that
is already marked is left alone, so running the step twice gives the same files.
"""
from __future__ import annotations

import re
from pathlib import Path

PAP = Path(__file__).resolve().parents[1] / "paper"

MIN, MAX = "min", "max"

# --- names (as printed after tables_v18.harmonise_terms) ------------------------------------
BASELINES = {"RB-React", "RB-TOU", "MPC ($R=0$)", "MPC (tuned $R$)", "SMPC ($N=10$)", "Q-MPC (P10 wind)",
             "MPC + month-end value", "Constant-reserve MPC", "Constant-reserve MPC, base",
             "Strongest constant-reserve MPC", "Strongest constant-reserve MPC$^{a}$",
             "MPC, constant $R$ (LP)", "MPC, constant $R$ (MILP)", "MPC, constant $R$ (MILP, ME)"}
SMPC_ROWS = {"SMPC $N=10$ (stream 1, main)", "SMPC $N=10$ (stream 2)", "SMPC $N=10$ (stream 3)", "SMPC $N=25$"}
# row of the proposed controller -> label (one per table)
CR = {"CR-MPC": "CR-MPC (proposed)"}
CR_BASE = {"CR-MPC, base": "CR-MPC (proposed), base"}
CR_MILP = {"CR-MPC (MILP)": "CR-MPC (proposed, MILP)"}
# names inside "A vs B" rows
PAIR_BASELINES = {"RB-React", "RB-TOU", "MPC ($R=0$)", "MPC (tuned $R$)", "SMPC ($N=10$)", "Q-MPC (P10 wind)",
                  "MPC + ME", "MPC + month-end value", "strongest MPC"}

# --- caption sentences ----------------------------------------------------------------------
def who(m="CR-MPC", variants=None, refs=None, extra=""):
    """Caption sentences naming the proposed controller, its variants and the reference rows.
    variants, refs: (text, plural); extra: another quantity that is not ranked."""
    s = f"{m} (proposed) is compared with the baseline controllers."
    if variants:
        s += f" {variants[0]} {'are variants' if variants[1] else 'is a variant'} of the proposed method."
    if refs:
        r = refs[0]
        kind = ("perfect forecasts or perfect information" if "PF" in r and ("bound" in r or "incumbent" in r)
                else "perfect forecasts" if "PF" in r else "perfect information")
        s += f" {r} {'are reference benchmarks' if refs[1] else 'is a reference benchmark'} ({kind})."
    subj = []
    if variants:
        subj.append("variants")
    if refs:
        subj.append("references")
    if extra:
        subj.append(extra)
    if subj:
        single = len(subj) == 1 and not extra and refs and not refs[1] and not variants
        text = "It" if single else " and ".join(subj)
        s += " " + text[0].upper() + text[1:] + (" is" if single or (subj == [extra]) else " are") + " not ranked."
    return s


NOTE_COL = ("values of {m} (proposed) that are at least as good as those of every baseline {axis} "
            "(an equal baseline value is also bold)")
NOTE_FIRST = " Where a cell holds two values, only the first (cost) is compared."
NOTE_PAIR = "mean differences in favor of {m} (proposed)"
NOTE_PAIR_SIG = "mean differences in favor of {m} (proposed) with $p<0.05$"
COL, ROW = "in the same column", "in the same row"

# --- one specification per table -------------------------------------------------------------
# prop:  {row name: label} of the proposed controller
# col:   compare the proposed row with the baseline rows within each column; (column, value in cell, direction)
# row:   compare columns within each row; (proposed column, [baseline columns], direction)
# sign:  paired differences; (column, [values in cell]); the sign that favors the proposed controller is
#        read from the "A vs B" name, or given per row (rows) or for all rows (orient: -1 negative favors it)
# heads: replacements in the header lines, who: caption sentence, m: name used in the bold note
PF = ("PF-MPC", False)
SPECS = {
    "tab_loyo_main.tex": dict(prop=CR, col=[(1, 0, MIN), (2, 0, MIN), (4, 0, MIN), (5, 0, MAX),
                                            (7, 0, MIN), (8, 0, MIN), (10, 0, MIN), (11, 0, MAX)],
                              who=who(variants=("CR-MPC + month-end value", False), refs=("PF-MPC and the bounds", True))),
    "tab_loyo.tex": dict(prop=CR, col=[(1, 0, MIN), (2, 0, MIN), (3, 0, MIN), (5, 0, MIN), (6, 0, MAX), (7, 0, MIN)],
                         who=who(variants=("CR-MPC (inventory score)", False),
                                 refs=("PF-MPC, CR-MPC with perfect demand or wind, and the bounds", True))),
    "tab_pairs_main.tex": dict(sign=[dict(cols=[(1, [0]), (2, [0])], pcol=5)],
                               who=who(variants=("CR-MPC + ME and the inventory score", True))),
    "tab_loyopairs.tex": dict(sign=[dict(cols=[(1, [0])], pcol=4)],
                              who=who(variants=("CR-MPC (inventory score)", False), refs=PF)),
    "S_tab_est.tex": dict(sign=[dict(name_col=1, cols=[(2, [0]), (3, [0]), (4, [0]), (5, [0])])],
                          who=who(variants=("The inventory score", False))),
    "tab_strongest.tex": dict(prop=CR_BASE, col=[(c, 0, MIN) for c in range(1, 6)], first_only=True,
                              who=who(variants=("CR-MPC with the same selection", False),
                                      refs=("The offline bound", False)),
                              sign=[dict(rows={"CR-MPC, base (\\%)": -1}, cols=[(c, [0]) for c in range(1, 6)])]),
    "tab_indicators.tex": dict(prop=CR, col=[(1, 0, MAX), (3, 0, MIN), (4, 0, MAX), (5, 0, MIN), (6, 0, MIN),
                                             (8, 0, MAX), (10, 0, MIN), (11, 0, MAX), (12, 0, MIN), (13, 0, MIN)],
                               who=who(refs=("PF-MPC and the guard bound", True), extra="grid electricity")),
    "tab_minload.tex": dict(prop=CR_MILP, m="CR-MPC (MILP)",
                            col=[(1 + 4 * b + k, 0, d) for b in range(3) for k, d in enumerate((MIN, MIN, MIN, MAX))],
                            who=who("CR-MPC with the MILP planner", variants=("CR-MPC (LP) and CR-MPC (MILP, ME)", True),
                                    refs=("PF-MPC and the offline incumbent", True))),
    "tab_mr.tex": dict(row=[(5, [1, 3], MIN), (6, [2, 4], MIN)], axis=ROW, m="RMR-MPC",
                       heads=[("\\multicolumn{2}{c}{RMR-MPC}", "\\multicolumn{2}{c}{RMR-MPC (proposed)}")],
                       sign=[dict(orient=-1, cols=[(9, [0, 3])])],
                       who="RMR-MPC (proposed) is compared with two baselines, the rule-based controller and the "
                           "strongest online controller. The latter can be CR-MPC, the other proposed controller, "
                           "as in the fixed-contract regime. PF-MR and the bound are reference benchmarks (perfect "
                           "forecasts or perfect information) and are not ranked."),
    # tab_mr2.tex: column head "RMR-MPC (proposed)" and the comparison are written by analyze_mr2.py
    "tab_mr2.tex": dict(row=[(3, [1], MIN), (4, [2], MIN)], axis=ROW, m="RMR-MPC",
                        sign=[dict(orient=-1, cols=[(7, [0]), (9, [0])])],
                        who="The best baseline can be the month-aware CR-MPC, a variant of the other proposed controller "
                            "(selected in most folds under monthly accounting and with the fixed contract). PF-MR (the "
                            "planner with perfect forecasts) and the bound are reference benchmarks and are not ranked."),
    "tab_event_main.tex": dict(prop=CR, col=[(1, 0, MAX), (2, 0, MAX), (3, 0, MAX), (4, 0, MIN), (5, 0, MIN)],
                               who=who(refs=PF)),
    "tab_event.tex": dict(prop=CR, col=[(1, 0, MAX), (2, 0, MAX), (3, 0, MAX), (4, 0, MIN), (5, 0, MIN), (6, 0, MIN),
                                        (7, 0, MIN)], who=who(refs=PF)),
    "tab_tiebreak_main.tex": dict(row=[(4, [2, 3], MIN)], axis=ROW, first_only=True,
                                  heads=[("& CR-MPC &", "& CR-MPC (proposed) &")], who=who(refs=PF)),
    "tab_tiebreak.tex": dict(row=[(4, [2, 3, 6], MIN)], axis=ROW, first_only=True,
                             heads=[("& CR-MPC &", "& CR-MPC (proposed) &")], who=who(refs=("PF-MPC and the bound", True))),
    "tab_regimes.tex": dict(row=[(5, [1, 2, 3, 4], MIN)], axis=ROW, first_only=True,
                            heads=[("& CR-MPC &", "& CR-MPC (proposed) &")], who=who(refs=("PF-MPC and the bound", True))),
    "tab_regimes_main.tex": dict(row=[(4, [1, 2, 3], MIN)], axis=ROW, first_only=True,
                                 heads=[("& CR-MPC &", "& CR-MPC (proposed) &")], who=who(refs=("The bound", False))),
    "tab_sens.tex": dict(row=[(6, [1, 2, 3, 4], MIN), (7, [1, 2, 3, 5], MIN)],
                         axis="in the same row with the same T or R setting mode",
                         heads=[("\\multicolumn{2}{c}{CR-MPC}", "\\multicolumn{2}{c}{CR-MPC (proposed)}")],
                         who=who(refs=PF)),
    "S_tab_penalty.tex": dict(prop=CR, col=[(c, 0, MIN) for c in (1, 2, 3)], first_only=True,
                              sign=[dict(cols=[(1, [0]), (2, [0]), (3, [0])])],
                              who=who(variants=("CR-MPC + month-end value", False), refs=("The bound", False))),
    "S_tab_ciother.tex": dict(prop=CR, col=[(c, 0, MIN) for c in (1, 2, 3)], first_only=True,
                              sign=[dict(cols=[(1, [0]), (2, [0]), (3, [0])])],
                              who=who(refs=("PF-MPC and the bounds", True))),
    "S_tab_chrono.tex": dict(prop=CR, col=[(c, 0, MIN if c % 2 else MAX) for c in range(1, 9)],
                             who=who(refs=("PF-MPC and the guard bound", True))),
    "S_tab_tariff.tex": dict(prop=CR, col=[(c, 0, MIN) for c in range(1, 9)],
                             sign=[dict(cols=[(c, [0]) for c in range(1, 5)])],
                             who=who(refs=("PF-MPC and the guard bound", True))),
    "S_tab_smpc.tex": dict(prop=CR, baselines=SMPC_ROWS, col=[(1, 0, MIN), (4, 0, MIN), (6, 0, MIN)], block=0,
                           sign=[dict(orient=-1, cols=[(3, [0])], block=0), dict(orient=+1, cols=[(3, [0])], block=1)],
                           who="CR-MPC (proposed) is compared with the scenario MPC (SMPC) and constant-reserve MPC baselines."),
    # labels and caption only (reserve diagnostics and formulation comparison, not ranked)
    "tab_coverage.tex": dict(who="The CR-MPC rows show the reserve of the proposed controller at several miscoverage "
                                 "levels $\\alpha$, the inventory-score rows a variant of it and the constant-reserve rows "
                                 "baselines. The diagnostics are descriptive and are not ranked."),
    "tab_carbonforms.tex": dict(heads=[("{Monthly CR-MPC}", "{Monthly CR-MPC (proposed)}")],
                                who="The last two columns give CR-MPC (proposed), the others perfect-information bounds."),
}
SPECS["tab_coverage_main.tex"] = SPECS["tab_coverage.tex"]
for _f in ("tab_loyo.tex", "tab_loyopairs.tex", "tab_coverage.tex", "tab_tiebreak.tex", "tab_event.tex",
           "tab_regimes.tex", "tab_tiebreak_main.tex", "tab_event_main.tex", "tab_carbonforms.tex"):
    SPECS["S_" + _f] = SPECS[_f]
SPECS["S_tab_sens.tex"] = SPECS["tab_sens.tex"]

# --- cell handling --------------------------------------------------------------------------------
_NUM = re.compile(r"(?:\$[-+]\$|[-+])?\d+(?:\.\d+)?")
_MC = re.compile(r"^(\s*\\multicolumn\{\d+\}\{[^}]*\}\{)(.*)(\}\s*)$")


def _split(line):
    """Cells of a table row (whitespace kept), or None if the line is not a row."""
    s = line.rstrip()
    if "&" not in s or not s.endswith("\\\\"):
        return None
    return re.split(r"(?<!\\)&", s[:-2])


def _join(cells):
    return "&".join(cells) + "\\\\"


def _numbers(cell):
    """[(value, start, end)] of the numbers printed in a cell (inside \\multicolumn if any)."""
    off, inner = 0, cell
    m = _MC.match(cell)
    if m:
        off, inner = m.start(2), m.group(2)
    out = []
    for t in _NUM.finditer(inner):
        tok = t.group(0).replace("$-$", "-").replace("$+$", "+")
        out.append((float(tok), off + t.start(), off + t.end()))
    return out


def _value(cells, col, part):
    if col >= len(cells):
        return None
    n = _numbers(cells[col])
    return n[part][0] if len(n) > part else None


def _bold(cells, col, parts):
    """Set the given values of a cell in bold (right to left, so earlier spans stay valid)."""
    c = cells[col]
    spans = [x for i, x in enumerate(_numbers(c)) if i in parts]
    for _, a, b in sorted(spans, key=lambda x: -x[1]):
        tok = c[a:b]
        c = c[:a] + (r"\textbf{\boldmath" if tok.startswith("$") else r"\textbf{") + tok + "}" + c[b:]
    cells[col] = c


def _at_least_as_good(v, best, direction):
    return v <= best if direction == MIN else v >= best


def _best(vals, direction):
    return min(vals) if direction == MIN else max(vals)


def _significant(cell):
    """True if the "W, p" cell reports p < 0.05 (e.g. "36/36, $<$0.001" or "28/36, 0.012")."""
    tail = cell.split(",")[-1]
    if "<" in tail:
        return True
    n = re.findall(r"\d*\.\d+|\d+", tail)
    return bool(n) and float(n[-1]) < 0.05


def _pair_orient(name):
    """-1 if 'CR-MPC vs baseline', +1 if 'baseline vs CR-MPC', otherwise 0."""
    if " vs " not in name:
        return 0
    a, b = (x.strip() for x in name.split(" vs ", 1))
    if a == "CR-MPC" and b in PAIR_BASELINES:
        return -1
    if b == "CR-MPC" and a in PAIR_BASELINES:
        return +1
    return 0


def _label_pair(name):
    m = re.match(r"^(\s*)(.+?) vs (.+?)(\s*)$", name)
    if not m:
        return name
    a, b = m.group(2), m.group(3)
    a = "CR-MPC (proposed)" if a == "CR-MPC" else a
    b = "CR-MPC (proposed)" if b == "CR-MPC" else b
    return f"{m.group(1)}{a} vs {b}{m.group(4)}"


# --- table processing --------------------------------------------------------------------------------
def _rows(lines):
    """[(line index, block, cells)] of the body rows; a block is one tabular or one panel of it."""
    out, block, body = [], -1, False
    for i, ln in enumerate(lines):
        st = ln.strip()
        if "\\begin{tabular}" in ln:
            block += 1; body = False
            continue
        if not body:
            body = st.startswith("\\midrule")
            continue
        if re.match(r"\\multicolumn\{\d+\}\{l\}", st):
            block += 1                      # panel title row, e.g. \multicolumn{7}{l}{\emph{Monthly accounting}}
            continue
        cells = _split(ln)
        if cells:
            out.append((i, block, cells))
    return out


def style(text, spec):
    if "\\textbf" in text or (spec.get("who") and spec["who"] in text):
        return text                         # already marked
    lines = text.split("\n")
    rows = _rows(lines)
    used = set()                            # kinds of bold actually set
    prop = spec.get("prop", {})
    base = spec.get("baselines", BASELINES)
    m = spec.get("m", "CR-MPC")

    # column comparisons: proposed row against the baseline rows of the same block
    for col, part, d in spec.get("col", []):
        for blk in sorted({b for _, b, _ in rows}):
            if spec.get("block") is not None and blk != spec["block"]:
                continue
            R = [c for _, b, c in rows if b == blk]
            pv = [(c, _value(c, col, part)) for c in R if c[0].strip() in prop]
            bv = [(c, _value(c, col, part)) for c in R if c[0].strip() in base]
            pv = [x for x in pv if x[1] is not None]; bv = [x for x in bv if x[1] is not None]
            if not pv or not bv:
                continue
            bb = _best([v for _, v in bv], d)
            for c, v in pv:
                if _at_least_as_good(v, bb, d):
                    _bold(c, col, [part]); used.add("col")
                    if v == bb:                 # tie: the baseline is bold as well
                        for cb, vb in bv:
                            if vb == bb:
                                _bold(cb, col, [part])

    # row comparisons (one column per controller)
    for pcol, bcols, d in spec.get("row", []):
        for _, _, c in rows:
            p = _value(c, pcol, 0)
            bv = [(k, _value(c, k, 0)) for k in bcols]
            bv = [(k, v) for k, v in bv if v is not None]
            if p is None or not bv:
                continue
            bb = _best([v for _, v in bv], d)
            if _at_least_as_good(p, bb, d):
                _bold(c, pcol, [0]); used.add("col")
                if p == bb:
                    for k, v in bv:
                        if v == bb:
                            _bold(c, k, [0])

    # paired differences
    for sp in spec.get("sign", []):
        nc = sp.get("name_col", 0)
        for _, blk, c in rows:
            if sp.get("block") is not None and blk != sp["block"]:
                continue
            name = c[nc].strip() if nc < len(c) else ""
            if "rows" in sp:
                o = sp["rows"].get(name, 0)
            elif sp.get("orient") is not None:
                o = sp["orient"]
            else:
                o = _pair_orient(name)
            if not o:
                continue
            if "pcol" in sp:
                used.add("sig")
                if not _significant(c[sp["pcol"]] if sp["pcol"] < len(c) else ""):
                    continue
            for col, parts in sp["cols"]:
                if col >= len(c):
                    continue
                n = _numbers(c[col])
                good = [k for k in parts if k < len(n) and n[k][0] * o > 0]
                if good:
                    _bold(c, col, good); used.add("pair")

    # labels
    for i, _, c in rows:
        s = c[0].strip()
        if s in prop:
            c[0] = c[0].replace(s, prop[s])
        for k in (0, 1):
            if k < len(c) and " vs " in c[k]:
                c[k] = _label_pair(c[k])
        lines[i] = _join(c)
    first_body = next((i for i, ln in enumerate(lines) if ln.strip().startswith("\\midrule")), len(lines))
    for old, new in spec.get("heads", []):
        for i in range(first_body):
            lines[i] = lines[i].replace(old, new)

    # caption sentences
    note = [spec["who"]] if spec.get("who") else []
    bold = ([NOTE_COL.format(m=m, axis=spec.get("axis", COL))] if "col" in used else []) + \
        ([(NOTE_PAIR_SIG if "sig" in used else NOTE_PAIR).format(m=m)] if "pair" in used else [])
    if bold:
        note.append("Bold: " + ", and ".join(bold) + "." + (NOTE_FIRST if "col" in used and spec.get("first_only") else ""))
    if note:
        for i, ln in enumerate(lines):
            if ln.startswith("\\caption{") and ln.rstrip().endswith("}"):
                s = ln.rstrip()
                lines[i] = s[:-1] + " " + " ".join(note) + "}"
                break
    return "\n".join(lines)


def style_all():
    n = 0
    for f, spec in SPECS.items():
        p = PAP / f
        if not p.exists():
            continue
        s0 = p.read_text()
        s = style(s0, spec)
        if s != s0:
            p.write_text(s, newline="\n"); n += 1
    print(f"proposed methods marked in {n} tables")


if __name__ == "__main__":
    style_all()
