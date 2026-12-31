"""Mark the proposed methods in the generated LaTeX tables and set the table captions.

Last table step, called at the end of tables_supp.py (after the term and caption clean-up), so
that it sees every table in paper/, including the supplementary copies.

The paper proposes two controllers: the conformal-reserve MPC (CR-MPC, evaluated in every
experiment) and its period-aware extension, the multi-resolution planner (RMR-MPC).  For each
table that evaluates one of them:

* the row (or column head) of the proposed controller is labeled "(proposed)".  Only the
  controller that the text treats as the proposed one in that regime is labeled (with the
  minimum load: CR-MPC with the MILP planner);
* a value of the proposed controller is set in bold when it is at least as good as the value of
  every baseline in the same column (or in the same row, for tables with one column per
  controller).  Values are compared as printed, so equal printed values are ties; a tied
  baseline value is set in bold too.  Variants and reference benchmarks are not compared.
  Where the proposed controller is not best, nothing is bold;
* in paired comparisons of the proposed controller with a baseline, a mean difference is set in
  bold when its sign favors the proposed controller and, in tables that report a Wilcoxon
  signed-rank p-value, that p-value is below 0.05.  Intervals, win counts and p-values are
  never bold;
* the caption (and, where given, the table note) is replaced by the short text in CAPTIONS and
  NOTES.  The bold rule is stated once in the text of each document, so the captions of the
  Supplementary Material do not repeat it.

No number is changed.  Running the step twice gives the same files.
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

# --- one specification per table -------------------------------------------------------------
# prop:  {row name: label} of the proposed controller
# col:   compare the proposed row with the baseline rows within each column; (column, value in cell, direction)
# row:   compare columns within each row; (proposed column, [baseline columns], direction)
# sign:  paired differences; (column, [values in cell]); the sign that favors the proposed controller is
#        read from the "A vs B" name, or given per row (rows) or for all rows (orient: -1 negative favors it)
# heads: replacements in the header lines
SPECS = {
    "tab_loyo_main.tex": dict(prop=CR, col=[(1, 0, MIN), (2, 0, MIN), (4, 0, MIN), (5, 0, MAX),
                                            (7, 0, MIN), (8, 0, MIN), (10, 0, MIN), (11, 0, MAX)]),
    "tab_loyo.tex": dict(prop=CR, col=[(1, 0, MIN), (2, 0, MIN), (3, 0, MIN), (5, 0, MIN), (6, 0, MAX), (7, 0, MIN)]),
    "tab_pairs_main.tex": dict(sign=[dict(cols=[(1, [0]), (2, [0])], pcol=5)]),
    "tab_loyopairs.tex": dict(sign=[dict(cols=[(1, [0])], pcol=4)]),
    "S_tab_est.tex": dict(sign=[dict(name_col=1, cols=[(2, [0]), (3, [0]), (4, [0]), (5, [0])])]),
    "tab_strongest.tex": dict(prop=CR_BASE, col=[(c, 0, MIN) for c in range(1, 6)],
                              sign=[dict(rows={"CR-MPC, base (\\%)": -1}, cols=[(c, [0]) for c in range(1, 6)])]),
    "tab_indicators.tex": dict(prop=CR, col=[(1, 0, MAX), (3, 0, MIN), (4, 0, MAX), (5, 0, MIN), (6, 0, MIN),
                                             (8, 0, MAX), (10, 0, MIN), (11, 0, MAX), (12, 0, MIN), (13, 0, MIN)]),
    "tab_minload.tex": dict(prop=CR_MILP,
                            col=[(1 + 4 * b + k, 0, d) for b in range(3) for k, d in enumerate((MIN, MIN, MIN, MAX))]),
    "tab_mr.tex": dict(row=[(5, [1, 3], MIN), (6, [2, 4], MIN)],
                       heads=[("\\multicolumn{2}{c}{RMR-MPC}", "\\multicolumn{2}{c}{RMR-MPC (proposed)}")],
                       sign=[dict(orient=-1, cols=[(9, [0, 3])])]),
    # tab_mr2.tex: column head "RMR-MPC (proposed)" and the comparison are written by analyze_mr2.py
    "tab_mr2.tex": dict(row=[(3, [1], MIN), (4, [2], MIN)], sign=[dict(orient=-1, cols=[(7, [0]), (9, [0])])]),
    "tab_event_main.tex": dict(prop=CR, col=[(1, 0, MAX), (2, 0, MAX), (3, 0, MAX), (4, 0, MIN), (5, 0, MIN)]),
    "tab_event.tex": dict(prop=CR, col=[(1, 0, MAX), (2, 0, MAX), (3, 0, MAX), (4, 0, MIN), (5, 0, MIN), (6, 0, MIN),
                                        (7, 0, MIN)]),
    "tab_tiebreak_main.tex": dict(row=[(4, [2, 3], MIN)], heads=[("& CR-MPC &", "& CR-MPC (proposed) &")]),
    "tab_tiebreak.tex": dict(row=[(4, [2, 3, 6], MIN)], heads=[("& CR-MPC &", "& CR-MPC (proposed) &")]),
    "tab_regimes.tex": dict(row=[(5, [1, 2, 3, 4], MIN)], heads=[("& CR-MPC &", "& CR-MPC (proposed) &")]),
    "tab_regimes_main.tex": dict(row=[(4, [1, 2, 3], MIN)], heads=[("& CR-MPC &", "& CR-MPC (proposed) &")]),
    "tab_sens.tex": dict(row=[(6, [1, 2, 3, 4], MIN), (7, [1, 2, 3, 5], MIN)],
                         heads=[("\\multicolumn{2}{c}{CR-MPC}", "\\multicolumn{2}{c}{CR-MPC (proposed)}")]),
    "S_tab_penalty.tex": dict(prop=CR, col=[(c, 0, MIN) for c in (1, 2, 3)],
                              sign=[dict(cols=[(1, [0]), (2, [0]), (3, [0])])]),
    "S_tab_ciother.tex": dict(prop=CR, col=[(c, 0, MIN) for c in (1, 2, 3)],
                              sign=[dict(cols=[(1, [0]), (2, [0]), (3, [0])])]),
    "S_tab_chrono.tex": dict(prop=CR, col=[(c, 0, MIN if c % 2 else MAX) for c in range(1, 9)]),
    "S_tab_tariff.tex": dict(prop=CR, col=[(c, 0, MIN) for c in range(1, 9)],
                             sign=[dict(cols=[(c, [0]) for c in range(1, 5)])]),
    "S_tab_smpc.tex": dict(prop=CR, baselines=SMPC_ROWS, col=[(1, 0, MIN), (4, 0, MIN), (6, 0, MIN)], block=0,
                           sign=[dict(orient=-1, cols=[(3, [0])], block=0), dict(orient=+1, cols=[(3, [0])], block=1)]),
    "tab_carbonforms.tex": dict(heads=[("{Monthly CR-MPC}", "{Monthly CR-MPC (proposed)}")]),
}
for _f in ("tab_loyo.tex", "tab_loyopairs.tex", "tab_tiebreak.tex", "tab_event.tex", "tab_regimes.tex",
           "tab_tiebreak_main.tex", "tab_event_main.tex", "tab_carbonforms.tex"):
    SPECS["S_" + _f] = SPECS[_f]
SPECS["S_tab_sens.tex"] = SPECS["tab_sens.tex"]

# --- captions and table notes ----------------------------------------------------------------
# Main-text tables end with a short bold note; the Supplementary Material states the rule once.
BOLD_CR = " Bold: CR-MPC (proposed) at least as good as every baseline."
CAPTIONS = {
    # main text
    "tab_loyo_main.tex": "Controller comparison at 4~kgCO$_2$e/kgH$_2$ (36 leave-one-year-out scenarios). Cost and "
                         "Grid: dispatch cost and grid expenditure of the scoring window (M~KRW); Unmet in t; Gap: "
                         "excess of the whole-run objective $J$ over the guard bound." + BOLD_CR,
    "tab_pairs_main.tex": "Paired cost comparisons (36 scenarios). $\\Delta$: mean of $100(c_A/c_B-1)$, negative if A "
                          "is cheaper; $\\Delta_{\\bar c}$: difference of mean costs; CI$_{\\mid\\mathrm{yr}}$ and "
                          "CI$_{\\mathrm{yr}}$: 95\\% intervals within and across wind years; W: scenarios in which A "
                          "is cheaper, with Wilcoxon $p$. ME: month-end value. Bold: differences in favor of CR-MPC "
                          "(proposed) with $p<0.05$.",
    "tab_strongest.tex": "CR-MPC (proposed) against the strongest tested constant-reserve MPC in five regimes (36 "
                         "scenarios, 12 with the minimum load). Mean dispatch cost (M~KRW) with DSR; percentages are "
                         "mean paired differences of CR-MPC (negative if cheaper) with the scenarios in which it is "
                         "cheaper. Bold: costs and differences in which CR-MPC is at least as good as every baseline.",
    "tab_indicators.tex": "Economic and carbon indicators (36 scenarios, scoring window): hydrogen delivered (t), grid "
                          "electricity (MWh), grid expenditure per kilogram delivered (KRW/kg), wind share of the "
                          "electricity (\\%), wind curtailed (\\%) and run-average carbon intensity "
                          "(kgCO$_2$e/kgH$_2$)." + BOLD_CR,
    "tab_mr2.tex": "RMR-MPC (proposed) against the best baseline, the leave-one-year-out choice over all baseline "
                   "families (which may be month-aware CR-MPC). Cost: mean dispatch cost (M~KRW); gap: excess of $J$ "
                   "over the bound (\\%); $\\Delta$: mean paired cost difference (\\%) with wins, sign-flip $p$ and "
                   "per-year means; $\\Delta_J$: the same for $J$. PF-MR: RMR-MPC with perfect forecasts. With the "
                   "minimum load 12 (three modules) or 6 scenarios (one stack), otherwise 36. Bold: RMR-MPC at least "
                   "as good as the best baseline.",
    "tab_minload.tex": "Electrolyzer minimum load: three 1.1~MW modules ($m=20$\\%) and one 3.3~MW stack "
                       "($m=10$\\%). Cost and $J$ in M~KRW; Gap: excess of $J$ over the MILP dual bound (\\%); ME: "
                       "month-end value. Single-stack settings are the base-case ones of each fold (re-selected in "
                       "Supplementary Section~\\Sref{sec:S_mindiag}); last row: incumbent of the relaxed whole-run "
                       "MILP.",
    # Supplementary Material
    "S_tab_loyo.tex": "Full leave-one-year-out results at 4~kgCO$_2$e/kgH$_2$ under cumulative accounting (36 "
                      "scenarios). Cost: scoring window (M~KRW); $J$: whole-run objective; Gap: excess of $J$ over "
                      "the guard bound; $S_T$: final inventory.",
    "S_tab_loyopairs.tex": "Paired cost comparisons under cumulative accounting ($n=36$). $\\Delta$: mean relative "
                           "difference of A to B; CI$_{\\mid\\mathrm{yr}}$: 95\\% interval resampling realizations "
                           "within the three years; CI$_{\\mathrm{yr}}$: two-level bootstrap over years and "
                           "realizations; W: scenarios in which A is cheaper, with exact Wilcoxon $p$; per-year means.",
    "S_tab_est.tex": "Two estimands of a cost difference (36 scenarios): mean and median of scenario-level "
                     "differences $100(c_A/c_B-1)$, relative difference of mean costs and absolute mean difference "
                     "(M~KRW).",
    "S_tab_coverage.tex": "Reserve diagnostics pooled over 36 scenarios (descriptive; horizons overlap). Score and "
                          "Inventory: shares of issue times at which the net-supply score (Eq.~(\\Mref{eq:score}) of "
                          "the main text) or the realized inventory error of the committed plan did not exceed the "
                          "reserve; Breach: hours ending below $S_{\\min}+R_{t,0}$; $P(u\\mid\\cdot)$: share of those "
                          "hours with unmet demand.",
    "S_tab_tiebreak_main.tex": "Tie-break among equal-price hours, with purchases deferred (base case) or brought "
                               "forward (advance): mean dispatch cost (M~KRW) with DSR (36 scenarios).",
    "S_tab_carbonforms.tex": "Carbon-constraint formulations under both accounting periods. Gaps are changes of $J$ "
                             "relative to the guard bound; DSR and grid energy (MWh) cover the scoring window. The "
                             "last two columns give CR-MPC (proposed), the others perfect-information bounds.",
    "S_tab_regimes.tex": "Operating regimes (36 scenarios each): mean cost (M~KRW), DSR and gap of $J$ to the guard "
                         "bound of the same regime (\\%).",
    "S_tab_sens.tex": "One-at-a-time sensitivity under cumulative accounting (12 scenarios per variant): mean gap of "
                      "$J$ to the guard bound of the variant (\\%). T: settings transferred from the base case; R: "
                      "settings re-selected. With a different SEC the wind contract is re-sized to keep $r=1.0$.",
    "S_tab_penalty.tex": "Unmet-demand penalty under monthly accounting (12 scenarios, settings re-selected for each "
                         "penalty): mean cost (M~KRW) with DSR; the bottom rows give the mean paired difference of "
                         "CR-MPC and the scenarios in which it is cheaper.",
    "S_tab_boundsext.tex": "Upper bound on service and split inventory (perfect information, guard rows, 36 scenarios "
                           "per accounting period). Max-service: unmet demand minimized first, then $J$, with the final "
                           "inventory at least that of the cost-optimal bound (ST) or at least 500~kg (S0). Split: "
                           "equal site and station tanks whose total with hydrogen in transit equals the pooled tank, "
                           "6-h delivery delay. Cost in M~KRW; $S_T$: final inventory (kg).",
    "S_tab_ciother.tex": "Headroom for non-electricity emissions under monthly accounting (12 scenarios, settings "
                         "re-selected): the electricity allowance is $\\mathrm{CI}_{\\max}-\\mathrm{CI}_{\\mathrm{other}}$ "
                         "per kilogram, with $\\mathrm{CI}_{\\max}=4$ and illustrative "
                         "$\\mathrm{CI}_{\\mathrm{other}}\\in\\{0,1,2\\}$~kgCO$_2$e/kgH$_2$. Cost in M~KRW with DSR.",
    "S_tab_chrono.tex": "Chronological check of the 2022/23 fold (12 realizations): wind models trained only on data "
                        "before 1 November 2022 (chronological) or as in the main experiment (standard). Mean cost "
                        "(M~KRW) and DSR.",
    "S_tab_tariff.tex": "Tariff sensitivity: base-case industrial (Gap)~II against industrial (Eul) rates (36 "
                        "scenarios, settings re-selected for each tariff). Cost: mean dispatch cost (M~KRW); Gap: "
                        "excess of $J$ over the guard bound (\\%); lower part: mean paired cost differences with wins "
                        "and per-year means. Strongest constant-reserve MPC: tie-break and month-end value selected "
                        "with the reserve.",
    "S_tab_event_main.tex": "Event-level check (36 scenarios): each fill is served at its arrival minute and vehicles "
                            "do not wait. Re-selected settings are chosen on the event-level runs, transferred ones on "
                            "the hourly plant; incomplete fills and episodes (runs of hours with an incomplete fill) "
                            "refer to re-selected settings.",
    "S_tab_smpc.tex": "Scenario MPC (SMPC) by scenario count and sampling stream (36 scenarios), with the mean paired "
                      "cost difference to CR-MPC and its interval within years; lower block: larger counts on "
                      "subsets, compared on the same scenarios (positive: SMPC more expensive). Solve times with two "
                      "runs sharing two vCPUs.",
}
NOTES = {
    "tab_strongest.tex": "$^{a}$Reserve and variants selected together leave-one-year-out among the tested "
                         "implementations (TB, tie-break; ME, month-end value; LP/MILP, planner without or with the "
                         "minimum load). $^{b}$Three 1.1~MW modules with a 20\\% minimum load; the base rows use the LP "
                         "planner, and the bound is the incumbent of the relaxed whole-run MILP.",
}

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
    if "\\textbf" in text:
        return text                         # already marked
    lines = text.split("\n")
    rows = _rows(lines)
    prop = spec.get("prop", {})
    base = spec.get("baselines", BASELINES)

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
                    _bold(c, col, [part])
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
                _bold(c, pcol, [0])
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
                if not _significant(c[sp["pcol"]] if sp["pcol"] < len(c) else ""):
                    continue
            for col, parts in sp["cols"]:
                if col >= len(c):
                    continue
                n = _numbers(c[col])
                good = [k for k in parts if k < len(n) and n[k][0] * o > 0]
                if good:
                    _bold(c, col, good)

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

    return "\n".join(lines)


def caption(text, cap=None, note=None):
    """Replace the one-line caption and the table note (the line after \\raggedright\\footnotesize)."""
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if cap and ln.startswith("\\caption{"):
            lines[i] = "\\caption{" + cap + "}"
        elif note and "\\raggedright\\footnotesize " in ln:
            k = ln.index("\\raggedright\\footnotesize ") + len("\\raggedright\\footnotesize ")
            lines[i] = ln[:k] + note
    return "\n".join(lines)


def style_all():
    n = 0
    for f in sorted(set(SPECS) | set(CAPTIONS)):
        p = PAP / f
        if not p.exists():
            continue
        s0 = p.read_text()
        s = style(s0, SPECS[f]) if f in SPECS else s0
        s = caption(s, CAPTIONS.get(f), NOTES.get(f))
        if s != s0:
            p.write_text(s, newline="\n"); n += 1
    print(f"proposed methods marked and captions set in {n} tables")


if __name__ == "__main__":
    style_all()
