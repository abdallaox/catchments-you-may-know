"""LaTeX tables for the paper, built from the analysis CSVs (never typed by hand).

  table_performance.tex          main text, split 0: median test NSE and KGE of every model, gauged and ungauged,
                                 and CYMK-HBV minus each model per catchment (median difference, 95% bootstrap
                                 interval, share of catchments where CYMK-HBV is better)
  tableS_performance_split1.tex  the same for the second split

  python scripts/tables/make_tables.py      # -> paper/tables/
"""
import os
import sys
from pathlib import Path

import pandas as pd

for _d in ("training", "evaluation", "supplement", "figures"):          # scripts import helpers from each other
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _d))
from graph_runs import MAIN_LABEL  # noqa: E402

RUNS = Path(os.environ.get("GBHYDRO_RUN_DIR", Path(__file__).resolve().parents[2] / "results"))
A = RUNS / "analysis"
OUT = Path(__file__).resolve().parents[2] / "paper" / "tables"
# rows of the performance table: (label in the CSVs, label in the paper, group)
ROWS = [(MAIN_LABEL, "CYMK-HBV", "learned"), ("RPL-HBV", "RPL-HBV", "learned"),
        ("LC-HBV", "LC-HBV$^{a}$", "calibrated"),
        ("WAP3 (attributes)", "WAP3, attributes", "classical"), ("WAP3 (distance)", "WAP3, gauge distance", "classical"),
        ("Nearest (attributes)", "nearest neighbour, attributes", "classical"),
        ("Nearest gauge", "nearest neighbour, gauge distance", "classical"), ("SVR", "SVR", "classical"),
        ("Mean parameters", "mean parameters", "classical")]


def f(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def diff(p, split, st, other, ci=True):
    """Median difference CYMK-HBV minus other, and the share of catchments where CYMK-HBV is better. The resampled
    95% ranges are no longer printed; they stay in table_paired.csv (ci_low, ci_high)."""
    r = p[(p.ref == MAIN_LABEL) & (p.split == split) & (p.kind == "seed_median") & (p.set == st) & (p.other == other)]
    if r.empty:
        return "--", "--"
    r = r.iloc[0]
    better = f"{100 * r.ref_better:.0f}\\%"
    return f"${r.median_diff:+.3f}$", better


def better_cell(p, split, st, other):
    """Share of catchments where CYMK-HBV is better (the resampled ranges are not printed)."""
    r = p[(p.ref == MAIN_LABEL) & (p.split == split) & (p.kind == "seed_median") & (p.set == st) & (p.other == other)]
    if r.empty:
        return "--"
    r = r.iloc[0]
    cell = f"{100 * r.ref_better:.0f}\\%"
    return cell


def performance_simple(split, caption, label):
    """Main-text table: NSE and KGE of every model, and where CYMK-HBV is better (gauged and ungauged)."""
    m = pd.read_csv(A / "table_main.csv")
    m = m[(m.split == split) & (m.kind == "seed_median")].set_index("model")
    p = pd.read_csv(A / "table_paired.csv")
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}",   # fits the text width
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{gauged catchments} & \multicolumn{3}{c}{ungauged catchments} \\",
             r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
             r" & & & CYMK-HBV & & & CYMK-HBV \\",
             r"model & NSE & KGE & better & NSE & KGE & better \\", r"\midrule"]
    last = None
    for key, name, grp in ROWS:
        if key not in m.index:
            continue
        if last and grp != last:
            lines.append(r"\addlinespace")
        last = grp
        r = m.loc[key]
        bg = "--" if key == MAIN_LABEL else better_cell(p, split, "gauged", key)
        bu = "--" if key == MAIN_LABEL else better_cell(p, split, "ungauged", key)
        lines.append(f"{name} & {f(r['NSE gauged'])} & {f(r['KGE gauged'])} & {bg} & {f(r['NSE ungauged'])} & "
                     f"{f(r['KGE ungauged'])} & {bu} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def performance(split, caption, label, ci=True):
    m = pd.read_csv(A / "table_main.csv")
    m = m[(m.split == split) & (m.kind == "seed_median")].set_index("model")
    p = pd.read_csv(A / "table_paired.csv")
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
             r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{gauged catchments} & \multicolumn{4}{c}{ungauged catchments} \\",
             r"\cmidrule(lr){2-4} \cmidrule(lr){5-8}",
             r"model & NSE & KGE & CYMK-HBV minus model & NSE & KGE & CYMK-HBV minus model & CYMK-HBV better \\",
             r"\midrule"]
    last = None
    for key, name, grp in ROWS:
        if key not in m.index:
            continue
        if last and grp != last:
            lines.append(r"\addlinespace")
        last = grp
        r = m.loc[key]
        if key == MAIN_LABEL:
            dg, du, bu = "--", "--", "--"
        else:
            dg, _ = diff(p, split, "gauged", key, ci)
            du, bu = diff(p, split, "ungauged", key, ci)
        lines.append(f"{name} & {f(r['NSE gauged'])} & {f(r['KGE gauged'])} & {dg} & {f(r['NSE ungauged'])} & "
                     f"{f(r['KGE ungauged'])} & {du} & {bu} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def stability():
    s = pd.read_csv(A / "stability_summary.csv").set_index("set")
    rows = [("jaccard_top5", "overlap of the five largest donors between two seeds (1 = the same five)"),
            ("n_distinct", "different donors among the five largest of the five seeds (5 to 25)"),
            ("recurring_w", "share of the weight on donors in the five largest of at least three seeds"),
            ("km_top1", "distance between the largest donors of two seeds (km)"),
            ("nse_range", "range of the test NSE over the seeds")]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\caption{How stable the donors of CYMK-HBV are across the five seeds, median and interquartile range "
             r"over the catchments.}", r"\label{tab:s-stability}",
             r"\begin{tabular}{p{0.55\textwidth}cc}", r"\toprule",
             r"measure & ungauged (133) & validation (54) \\", r"\midrule"]
    def fmt(text, d):                                       # "14.00 (12.00-17.00)" -> "14 (12--17)"
        m, rng = text.split(" (")
        lo, hi = rng.rstrip(")").split("-")
        return f"{float(m):.{d}f} ({float(lo):.{d}f}--{float(hi):.{d}f})"
    dec = {"n_distinct": 0, "km_top1": 0}
    for col, name in rows:
        d = dec.get(col, 2)
        lines.append(f"{name} & {fmt(s.loc['ungauged', col], d)} & {fmt(s.loc['validation node', col], d)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def ablations():
    """Each variant minus CYMK-HBV, median NSE difference [95% bootstrap interval], ungauged and gauged, both splits;
    post-hoc top-k variants of seed 0 (posthoc_test.csv, split 0, ungauged only)."""
    import numpy as np
    from graph_runs import GROUPS_LABEL, NEURAL_LABEL
    p = pd.read_csv(A / "table_paired.csv")
    p = p[(p.ref == MAIN_LABEL) & (p.kind == "seed_median")]

    def cell(split, st, other):
        r = p[(p.split == split) & (p.set == st) & (p.other == other)]
        if r.empty:
            return "--"
        r = r.iloc[0]                                       # stored as CYMK-HBV minus other: flip the sign
        return f"${-r.median_diff:+.3f}$"

    def posthoc(method):
        ph = pd.read_csv(RUNS / "donor_s0" / "posthoc_test.csv")
        w = ph[ph.set == "held-out"].pivot_table(index="basin", columns="method", values="NSE")
        d = (w[method] - w["learned"]).dropna().to_numpy()
        return f"${np.median(d):+.3f}$"

    def seed0(run, st):
        """A variant trained on seed 0 only, against seed 0 of CYMK-HBV (metrics_test.csv of the two runs)."""
        v = pd.read_csv(RUNS / run / "metrics_test.csv")
        m = pd.read_csv(RUNS / "donor_s0" / "metrics_test.csv")
        v, m = v[v.set == st].set_index("basin").NSE, m[m.set == st].set_index("basin").NSE
        d = (v - m).dropna().to_numpy()
        return f"${np.median(d):+.3f}$"

    rows = [("fully neural (GATv2) score", cell(0, "ungauged", NEURAL_LABEL), cell(1, "ungauged", NEURAL_LABEL),
             cell(0, "gauged", NEURAL_LABEL), cell(1, "gauged", NEURAL_LABEL)),
            ("four process groups, each with its own donors", cell(0, "ungauged", GROUPS_LABEL),
             cell(1, "ungauged", GROUPS_LABEL), cell(0, "gauged", GROUPS_LABEL), cell(1, "gauged", GROUPS_LABEL)),
            ("largest donor only (seed 0, after training)", posthoc("top1"), "--", "--", "--"),
            ("five largest donors only (seed 0, after training)", posthoc("top5"), "--", "--", "--"),
            ("one donor only, in training (seed 0)", seed0("donor_hard_s0", "held-out"), "--",
             seed0("donor_hard_s0", "trained"), "--")]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Variants of CYMK-HBV: median difference in test NSE, variant minus CYMK-HBV, per catchment, "
             r"for the main and the second split. A negative "
             r"difference means the "
             r"variant is worse. The third and fourth rows change only how the trained model of seed 0 mixes its "
             r"donors. The last row is trained to borrow from exactly one donor and is compared with seed 0.}",
             r"\label{tab:s-ablations}",
             r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{ungauged catchments} & \multicolumn{2}{c}{gauged catchments} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
             r"variant & main split & second split & main split & second split \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    cap0 = ("Table~2 of the main text with the difference to each benchmark, for the main split. The difference "
            "is the median, over the catchments, of the NSE of CYMK-HBV minus that of the benchmark in the same "
            "catchment. The last column is the share of ungauged "
            "catchments in which CYMK-HBV is better. $^{a}$Upper reference for the ungauged catchments.")
    cap1 = ("As Table~\\ref{tab:s-performance-split0}, for the second split with a different random set of 133 "
            "ungauged catchments.")
    cap_main = ("Median test NSE and KGE (1998 to 2008) of CYMK-HBV and the benchmarks in 481 gauged and 132 "
                "ungauged catchments, and the share of catchments in which CYMK-HBV has the higher NSE. "
                "$^{{a}}$The LC-HBV is "
                "calibrated on each catchment's own flow, so for the ungauged catchments it is an upper reference, "
                "not a regionalisation method.")
    (OUT / "table_performance.tex").write_text(performance_simple(0, cap_main, "tab:performance"))
    (OUT / "tableS_performance_split0.tex").write_text(performance(
        0, cap0,
        "tab:s-performance-split0"))
    (OUT / "tableS_performance_split1.tex").write_text(performance(
        1, cap1,
        "tab:s-performance-split1"))
    (OUT / "tableS_stability.tex").write_text(stability())
    (OUT / "tableS_ablations.tex").write_text(ablations())
    for p in sorted(OUT.glob("*.tex")):
        print("wrote", p)


if __name__ == "__main__":
    main()
