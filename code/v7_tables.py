"""Numerical reductions and table layout from the v7 manuscript build."""
from collections import defaultdict
from statistics import mean, stdev
DISPLAY = {"v6-CascadeILS":"CascadeILS","v6-OrderLocalILS":"OrderLocalILS"}
COHORTS=("Development","Held-out","Matrix")

def compute_seed_stats(multi, multi_spec):
    groups = defaultdict(list)
    differences = defaultdict(list)
    inputs = defaultdict(set)
    block = defaultdict(dict)
    for r, c in multi:
        cohort, seed, ms, arm = r["cohort"], r["seed"], c["budget_ms"], c["arm"]
        s = 100 * (r["H"] - c["value"]) / r["H"]
        inputs[cohort, seed].add(r["key"])
        groups[cohort, ms, arm, seed].append(s)
        block[cohort, ms, seed, r["key"]][arm] = s
    seed_values = multi_spec["seeds"]
    assert seed_values == [1, 2, 3, 4, 5]
    for cohort, n in zip(COHORTS, (360, 120, 240), strict=True):
        assert len(inputs[cohort, 1]) == n
        assert all(inputs[cohort, seed] == inputs[cohort, 1] for seed in seed_values)
    for (cohort, ms, seed, _), arms in block.items():
        v = arms["v6-CascadeILS"] - arms["Matched-ILS"]
        differences[cohort, ms, seed].append(v)
    seed_means = {}
    for cohort in COHORTS:
        for ms in (100, 500):
            for arm in [*multi_spec["arms"], "Paired gain vs. Matched-ILS"]:
                data = [mean(groups[cohort, ms, arm, seed]) if arm in multi_spec["arms"]
                        else mean(differences[cohort, ms, seed]) for seed in seed_values]
                seed_means[cohort, ms, arm] = (mean(data), stdev(data), data)
    return seed_means


def compute_closure(exact):
    exact_groups = defaultdict(list)
    for row, call in exact:
        o, upper_o = row["bounds"]["O"]
        h, v = row["H"], call["value"]
        assert o == upper_o and o <= v <= h
        lo = min(row["bounds"][k][0] for k in "SM")
        hi = min(row["bounds"][k][1] for k in "SM")
        if call["arm"] in ("Order-EFT", "Assign-Local"):
            conditional = "S" if call["arm"] == "Order-EFT" else "M"
            assert v >= row["bounds"][conditional][0], (row["key"], call)
        exact_groups[row["cohort"], call["budget_ms"], call["arm"]].append(
            (None if h == o else 100 * (h-v)/(h-o), v < lo, v < hi, lo == hi, lo > o))
    closure = {}
    for key, values in exact_groups.items():
        eligible = [r[0] for r in values if r[0] is not None]
        n = len(values)
        assert n == (240 if key[0] == "Synthetic" else 28)
        closure[key] = dict(mean=mean(eligible), eligible=len(eligible), n=n,
                            certain=sum(r[1] for r in values), possible=sum(r[2] for r in values),
                            closed_min=sum(r[3] for r in values),
                            joint_gap_positive=sum(r[4] for r in values))
    return closure


def table(caption, label, headers, data, alignment, note, full_width=False):
    end = r" \\"
    opening = [rf"\begin{{tabular}}{{@{{}}{alignment}@{{}}}}"]
    closing = r"\end{tabular}"
    if full_width:
        opening = [r"\setlength{\tabcolsep}{4pt}",
                   rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{alignment}@{{}}}}"]
        closing = r"\end{tabular*}"
    lines = [r"\begin{table*}[!t]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", r"\footnotesize",
             *opening, r"\toprule",
             headers, r"\midrule", *[" & ".join(row) + end for row in data],
             r"\bottomrule", closing, r"\par\smallskip",
             rf"\parbox{{0.94\textwidth}}{{\raggedright {note}}}", r"\end{table*}", ""]
    return "\n".join(lines)


def value_range(low, high, places=2):
    if round(low, places) == round(high, places):
        return f"{low:.{places}f}"
    return f"{low:.{places}f} to {high:.{places}f}"


def multi_table(seed_stats, multi_arms):
    header = (r" & \multicolumn{2}{c}{Development scalar} & \multicolumn{2}{c}{Held-out scalar}"
              r" & \multicolumn{2}{c}{Asymmetric matrix} \\"
              "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}"
              "\n" r"Method & 100 ms & 500 ms & 100 ms & 500 ms & 100 ms & 500 ms \\")
    multi_diffs = "Paired gain vs. Matched-ILS"
    multi_data = []
    for arm in [*multi_arms, multi_diffs]:
        row = [DISPLAY.get(arm, arm)]
        for cohort in COHORTS:
            for ms in (100, 500):
                mu, sd, _ = seed_stats[cohort, ms, arm]
                row.append(f"${mu:.3f}\\pm {sd:.3f}$")
        multi_data.append(row)
    return table(
        "Repeated HEFT-start comparisons. Each entry gives the mean and sample standard deviation across five seeds. The last row compares CascadeILS with Matched-ILS in percentage points.",
        "tab:multiseed", header, multi_data, "lrrrrrr",
        "For each seed, savings are first averaged over the same inputs. Variation across seeds includes differences in the number of evaluations completed before the deadline.",
        full_width=True)


def exact_table(closure, exact_arms):
    exact_header = (r"& & \multicolumn{2}{c}{Synthetic} & \multicolumn{2}{c}{Application-derived} \\"
                    "\n" r"\cmidrule(lr){3-4}\cmidrule(l){5-6}"
                    "\n" r"Method & Budget & Closure (\%) & Beyond $\min(S, M)$ (\%)"
                    r" & Closure (\%) & Beyond $\min(S, M)$ (\%) \\")
    exact_data = []
    for arm in exact_arms:
        for ms in (100, 500):
            cells = [DISPLAY.get(arm, arm), f"{ms} ms"]
            for cohort in ("Synthetic", "Application-derived"):
                x = closure[cohort, ms, arm]
                cells += [f"{x['mean']:.3f}",
                          value_range(100*x["certain"]/x["n"], 100*x["possible"]/x["n"], 3)]
            exact_data.append(cells)
    return table(
        "Recovery of the certified HEFT-to-optimum gap and strict crossings of the better one-sided optimum.",
        "tab:smoclosure", exact_header, exact_data, "llrrrr",
        "Closure is the mean fraction of the HEFT gap recovered on inputs with $H>O$. The last column for each test set counts schedules shorter than both restricted optima as a percentage of all inputs. A range gives the lowest and highest percentages consistent with the available bounds.")
