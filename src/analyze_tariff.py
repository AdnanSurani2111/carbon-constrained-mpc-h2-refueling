"""Tariff sensitivity: KEPCO industrial (Gap) II (base case) against industrial (Eul) rates.

Both tariffs are analyzed in the same way on the same 36 scenarios, with every setting selected
leave-one-year-out:
  * RB-React and RB-TOU on the extended threshold grid (stage rb_ext for the base tariff; the Eul
    stages run the same grid);
  * MPC with a tuned constant reserve, CR-MPC, PF-MPC and the guard bound (base tie-break);
  * under monthly accounting, MPC with the month-end value;
  * the strongest constant-reserve MPC and CR-MPC with the tie-break (and, monthly, the month-end
    value) selected together with the reserve, as in analyze_v18.strongest.

Writes outputs/tariff_summary.json and paper/S_tab_tariff.tex.
"""
from __future__ import annotations

import json

import pandas as pd

from analyze_v16 import OUT, PAP, load, paired
from analyze_v18 import _loyo_fam

STAGES = {  # (tariff, accounting): base stage, tie-break stage, month-aware stage, rule-based stage
    ("gap2", "cumulative"): ("rev", "tiebreak", None, "rb_ext"),
    ("gap2", "monthly"): ("monthly", "tiebreak_monthly", "monthly_aware", "rb_ext"),
    ("eul", "cumulative"): ("eul", "eul_tiebreak", None, None),
    ("eul", "monthly"): ("eul_monthly", "eul_tiebreak_monthly", "eul_aware", None),
}
PAIRS = [("CR-MPC", "RB-React"), ("CR-MPC", "RB-TOU"), ("CR-MPC", "MPC (tuned R)"),
         ("CR-MPC", "Strongest MPC"), ("Strongest MPC", "RB-React")]


def _tag(x, t):
    x = x.copy()
    x["hp_s"] = t + "|" + x.hp_s.astype(str)
    return x


def regime(tariff, per):
    bs, ts, aw, rs = STAGES[(tariff, per)]
    b, tb = load(bs), load(ts)
    rb = b
    if rs:
        r = load(rs)
        mon = r.cfg.astype(str).str.contains("monthly")
        rb = r[mon] if per == "monthly" else r[~mon]
    mpc = [_tag(b[b.ctrl == "MPC"], "defer"), _tag(tb[tb.ctrl == "MPC-adv"], "advance")]
    cr = [_tag(b[b.ctrl == "CR-MPC"], "defer"), _tag(tb[tb.ctrl == "CR-adv"], "advance")]
    fams = {"RB-React": rb[rb.ctrl == "RB-React"], "RB-TOU": rb[rb.ctrl == "RB-TOU"],
            "MPC (tuned R)": b[b.ctrl == "MPC"], "CR-MPC": b[b.ctrl == "CR-MPC"]}
    if aw:
        a = load(aw)
        base = b[(b.ctrl == "MPC") & b.hp_s.isin(["0", "25", "50", "100", "200"])].copy()
        base["hp_s"] = "[0, " + base.hp_s + "]"
        fams["MPC + month-end value"] = pd.concat([a[a.ctrl == "MPC-ME"], base], ignore_index=True)
        mpc.append(_tag(a[a.ctrl == "MPC-ME"], "defer+ME"))
        cr.append(_tag(a[a.ctrl == "CR-ME"], "defer+ME"))
    fams["Strongest MPC"] = pd.concat(mpc, ignore_index=True)
    fams["CR-MPC, variants selected"] = pd.concat(cr, ignore_index=True)
    fixed = [("PF-MPC", b[b.ctrl == "PF-MPC"]), ("Guard bound", b[b.ctrl == "Offline-prefix"])]
    t, ch = _loyo_fam(b, fams, fixed)
    bj = t[t.label == "Guard bound"].set_index(["year", "seed"]).J_full_MKRW
    t["gapJ"] = 100 * (t.J_full_MKRW.values / bj.loc[list(zip(t.year, t.seed))].values - 1)
    s = t.groupby("label").agg(cost=("total_cost_MKRW", "mean"), grid=("grid_cost_MKRW", "mean"),
                               gapJ=("gapJ", "mean"), DSR=("DSR", "mean"), n=("DSR", "size"))
    prs = {f"{x} vs {y}": paired(t, x, y, n_boot=4000) for x, y in PAIRS}
    return dict(summary=s.round(5).reset_index().to_dict("records"), chosen=ch.to_dict("records"), pairs=prs)


def fmt(v, d=1):
    return ("$-$" if v < 0 else "$+$") + f"{abs(v):.{d}f}"


def latex(res):
    rows = ["RB-React", "RB-TOU", "MPC (tuned R)", "CR-MPC", "MPC + month-end value", "Strongest MPC", "PF-MPC",
            "Guard bound"]
    names = {"MPC (tuned R)": "MPC (tuned $R$)", "Strongest MPC": "Strongest constant-reserve MPC"}
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption{Tariff sensitivity: KEPCO industrial (Gap)~II rates of the base case against industrial (Eul) "
         r"rates (36 scenarios, settings selected leave-one-year-out for each tariff). Cost: mean dispatch cost of the "
         r"scoring window (M~KRW). Gap: mean difference of $J$ to the guard bound (\%). Lower part: mean paired "
         r"difference of dispatch cost (\%), with the number of scenarios in which the first controller is cheaper "
         r"and the means of the three test years. Strongest constant-reserve MPC: tie-break and, under monthly "
         r"accounting, month-end value selected together with the reserve.}",
         r"\label{tab:S_tariff}", r"\footnotesize", r"\begin{adjustbox}{max width=\textwidth}",
         r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{Cumulative accounting} & \multicolumn{4}{c}{Monthly accounting}\\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r" & \multicolumn{2}{c}{Gap~II} & \multicolumn{2}{c}{Eul} & \multicolumn{2}{c}{Gap~II} & "
         r"\multicolumn{2}{c}{Eul}\\",
         r"Controller & Cost & Gap & Cost & Gap & Cost & Gap & Cost & Gap\\", r"\midrule"]
    S = {k: {r["label"]: r for r in v["summary"]} for k, v in res.items()}
    for lab in rows:
        cells = []
        for k in ("gap2|cumulative", "eul|cumulative", "gap2|monthly", "eul|monthly"):
            r = S[k].get(lab)
            cells += [f"{r['cost']:.2f}", f"{r['gapJ']:.1f}"] if r else ["--", "--"]
        L.append(names.get(lab, lab) + " & " + " & ".join(cells) + r"\\")
    L += [r"\midrule", r"Paired difference & \multicolumn{2}{c}{Gap~II} & \multicolumn{2}{c}{Eul} & "
          r"\multicolumn{2}{c}{Gap~II} & \multicolumn{2}{c}{Eul}\\", r"\midrule"]
    pn = {"CR-MPC vs MPC (tuned R)": "CR-MPC vs MPC (tuned $R$)",
          "CR-MPC vs Strongest MPC": "CR-MPC vs strongest MPC", "Strongest MPC vs RB-React": "Strongest MPC vs RB-React"}
    for x, y in PAIRS:
        key = f"{x} vs {y}"
        cells = []
        for k in ("gap2|cumulative", "eul|cumulative", "gap2|monthly", "eul|monthly"):
            p = res[k]["pairs"][key]
            yr = ", ".join(fmt(v) for v in p["per_year"].values())
            cells.append(r"\multicolumn{2}{c}{" + f"{fmt(p['mean_rel_pct'])} ({p['wins']}/{p['n']}; {yr})" + "}")
        L.append(pn.get(key, key) + " & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main():
    res = {f"{tar}|{per}": regime(tar, per) for tar, per in STAGES}
    (OUT / "tariff_summary.json").write_text(json.dumps(res, indent=1, default=str), newline="\n")
    PAP.mkdir(exist_ok=True)
    (PAP / "S_tab_tariff.tex").write_text(latex(res), newline="\n")
    for k, v in res.items():
        print(f"== {k}")
        for r in v["summary"]:
            print(f"  {r['label']:28s} cost {r['cost']:8.2f}  grid {r['grid']:6.2f}  gapJ {r['gapJ']:6.2f}  "
                  f"DSR {r['DSR']:.4f}  n={r['n']}")
        for name, p in v["pairs"].items():
            print(f"  {name:32s} {p['mean_rel_pct']:+7.2f}%  wins {p['wins']}/{p['n']}  per-year "
                  f"{[round(x, 2) for x in p['per_year'].values()]}")
        print("  chosen:", [(c["test_year"], c["family"], c["hp"]) for c in v["chosen"]
                            if c["family"] in ("Strongest MPC", "RB-TOU", "CR-MPC")])


if __name__ == "__main__":
    main()
