"""Regenerate the v6 numerical assets from the read-only audited benchmark.

Run with python -B. The default target is paper/v6/generated. For an
independent replay, pass --output-dir PATH --tables-only; PATH will contain
metrics_macros.tex, metrics.json, and tables/*.tex.
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

# Protect the benchmark tree even when imported without the recommended -B.
sys.dont_write_bytecode = True
import numpy as np


PAPER = Path(__file__).resolve().parents[1]
BENCHMARK = PAPER.parents[1] / "v6_benchmark"
STEP4 = BENCHMARK / "step4_full_multistart"
DEFAULT_OUTPUT = PAPER / "generated"
MAIN_PANELS = (("scalar", "dev_pool"), ("scalar", "strict_unseen_pool"), ("matrix", "all"))
STARTS = ("HEFT", "PEFT", "IPPTS", "MPEFT")
POOLS = ("dev_pool", "strict_unseen_pool")
MATCHED = "Matched-ILS"
HGA = "HGA-Ph2"
BRKGA = "BRKGA-EFT-LS"
COHORT_NAMES = {
    ("scalar", "dev_pool"): "Scalar development",
    ("scalar", "strict_unseen_pool"): "Scalar held-out",
    ("matrix", "all"): "Matrix (pooled)",
    ("matrix", "dev_pool"): "Matrix development",
    ("matrix", "strict_unseen_pool"): "Matrix held-out",
}
SHORT_COHORT_NAMES = {MAIN_PANELS[0]: "Scalar dev.", MAIN_PANELS[1]: "Scalar held-out", MAIN_PANELS[2]: "Matrix"}


def load_step4():
    loader_spec = importlib.util.spec_from_file_location("loader", STEP4 / "loader.py")
    spec = importlib.util.spec_from_file_location("_v6_step4_report", STEP4 / "report.py")
    loader = importlib.util.module_from_spec(loader_spec)
    report = importlib.util.module_from_spec(spec)
    loader_spec.loader.exec_module(loader)
    previous = sys.modules.get("loader")
    sys.modules["loader"] = loader
    try:
        spec.loader.exec_module(report)
    finally:
        if previous is None:
            del sys.modules["loader"]
        else:
            sys.modules["loader"] = previous
    return report


def read_json(path):
    return json.loads(path.read_bytes())


def companion_metrics():
    adaptive_dev = BENCHMARK / "step3_2_adaptive" / "stats_summary.json"
    adaptive_eval = BENCHMARK / "step3_3_blind_and_matrix" / "stats_summary.json"
    rrega_path = BENCHMARK / "pilot20_v2" / "rrega_diagnostic.json"
    dev, evaluation, diagnostic = map(read_json, (adaptive_dev, adaptive_eval, rrega_path))
    adaptive = []
    for budget, entry in dev["budgets"].items():
        groups = entry["sections"]["strata"]
        reference = "v6-CascadeILS"
        all_pairs = groups["全部"]["pairs"]
        adaptive.append(dict(step="3.2", panel="scalar", pool="dev_pool", budget_ms=int(budget),
                             all=all_pairs[reference], large=entry["sections"]["bands"]["≥800 任务"]["pairs"][reference],
                             cycles_vs_matched=entry["sections"]["real_families"]["cycles"]["pairs"][MATCHED],
                             realized_pin_shift=entry["route"]["ccr_contrasts"]["realized_pin_pct"]))
    for panel in ("scalar", "matrix"):
        groups = evaluation[panel]["groups"]
        for budget, entry in groups["All"]["budgets"].items():
            adaptive.append(dict(step="3.3", panel=panel, pool="all" if panel == "matrix" else "strict_unseen_pool",
                                 budget_ms=int(budget), all=entry["adaptive"],
                                 large=groups["≥800 任务"]["budgets"][budget]["adaptive"]))

    rrega_runs = []
    for run in diagnostic["runs"]:
        summary = run["summary"]
        seed = summary["by_kind"]["seed"]["best_ticks"]
        children = [r for r in run["rows"] if r["kind"] == "child"]
        child_summary = summary["by_kind"]["child"]
        child_wins = sum(r["makespan"] < seed for r in children)
        if (len(children), child_wins, seed, run["truncated"]) != (
                child_summary["count"], child_summary["better_than_heft"], run["stats"]["heft_value"], False):
            raise ValueError("RREGA sampled trace disagrees with the pilot summary")
        replay_metrics = {}
        for policy in ("eft", "fixed_heft_machine"):
            values = [(r[f"{policy}_makespan"], r["original_makespan"]) for r in run["paired_replays"]]
            replay_metrics[policy] = dict(count=len(values), shorter=sum(v < s for v, s in values),
                                          better_than_heft=sum(v < seed for v, _ in values))
            if any(summary["same_order_replays"][policy][k] != v for k, v in replay_metrics[policy].items()):
                raise ValueError(f"RREGA replay disagrees with the pilot summary for {policy}")
        rrega_runs.append(dict(ccr=run["ccr"], budget_ms=run["budget_ms"], children=child_summary["count"],
                               children_beat_heft=child_wins, replays=replay_metrics))
    rrega = dict(scope=diagnostic["scope"], graph=diagnostic["graph"], sampling=diagnostic["sampling"],
                 interpretation=diagnostic["interpretation"], runs=rrega_runs)
    return dict(sources=[p.relative_to(BENCHMARK.parent).as_posix()
                         for p in (adaptive_dev, adaptive_eval, rrega_path)], adaptive=adaptive, rrega=rrega)


def arm_metrics(table):
    return {arm: dict(metrics, median_savings_pct=100 * (1 - metrics["median_ratio"]))
            for arm, metrics in table.items()}


def family_metrics(stats, cases):
    result = {}
    for kind in ("real", "synthetic"):
        groups = stats.partition([case for case in cases if case["kind"] == kind], lambda case: case["family"])
        families = {name: stats.describe_rows(rows) for name, rows in sorted(groups.items())}
        deltas = [row["mean_delta_pp"] for row in families.values()]
        result[kind] = dict(total=len(families), positive=sum(x > 0 for x in deltas),
                            zero=sum(x == 0 for x in deltas), negative=sum(x < 0 for x in deltas), families=families)
    return result


def compute_metrics(report, protocol, panels, audit):
    stats = report.stats
    focus = report.CASCADE
    arms = protocol["arms"]
    named = (MATCHED, HGA, BRKGA, report.TWO_STAGE, report.ORDER, report.ASSIGN, report.ABLATION)
    oracle_names = (report.BEST_EXTERNAL, report.BEST_SINGLE)
    boot = protocol["bootstrap"]
    report_rng = np.random.default_rng(boot["seed"])
    ablation_rng = np.random.default_rng(np.random.SeedSequence(boot["seed"], spawn_key=(1,)))
    additional_rng = np.random.default_rng(np.random.SeedSequence(boot["seed"], spawn_key=(2,)))
    heft_cells, multistart_cells, family_breakdown, ccr_cells = [], [], [], []

    for panel, starts in panels.items():
        for start, frames in starts.items():
            for sample, cohort in report.samples(panel, frames):
                pool = "all" if sample == "All" else next(key for key, name in report.POOLS.items() if name == sample)
                traits = {frame["graph"]: {} for frame in cohort}
                static_ratio = math.fsum(f["start"] / f["heft"] for f in cohort) / len(cohort)
                for budget in protocol["budgets_ms"]:
                    rows = [report.with_comparators(f, budget) for f in cohort]
                    s0_rows = [dict(f, heft=f["start"]) for f in rows]
                    heft = arm_metrics(stats.arm_table(rows, arms, budget))
                    s0 = heft if start == "HEFT" else arm_metrics(stats.arm_table(s0_rows, arms, budget))
                    strongest = max(report.EXTERNAL, key=lambda arm: heft[arm]["savings_pct"])
                    # Preserve the audited report's stream for its published intervals.
                    reported_refs = dict.fromkeys((strongest, HGA, BRKGA, report.BEST_EXTERNAL,
                                                  report.TWO_STAGE, report.ORDER, report.ASSIGN))
                    seeds = {ref: report_rng.integers(0, 2**63) for ref in reported_refs}
                    seeds[report.ABLATION] = ablation_rng.integers(0, 2**63)
                    key = dict(panel=panel, pool=pool, start=start, budget_ms=budget)
                    refs = (*named, *oracle_names)
                    cases = {ref: stats.paired_cases(rows, focus, ref, budget, traits, {}) for ref in refs}
                    comparisons, s0_comparisons = {}, {}
                    for ref in refs:
                        seed = seeds[ref] if ref in seeds else additional_rng.integers(0, 2**63)
                        comparisons[ref] = stats.comparison(cases[ref], boot["draws"], np.random.default_rng(seed))
                        if start == "HEFT":
                            s0_comparisons[ref] = comparisons[ref]
                        else:
                            s0_cases = stats.paired_cases(s0_rows, focus, ref, budget, traits, {})
                            s0_comparisons[ref] = stats.comparison(s0_cases, boot["draws"], np.random.default_rng(seed))
                    info = dict(**key, n_instances=len(cohort), n_topologies=stats.topology_count(cohort), arms=heft,
                                strongest_external=strongest, comparisons={ref: comparisons[ref] for ref in named},
                                oracles={ref: comparisons[ref] for ref in oracle_names})
                    if panel == "scalar":
                        multistart_cells.append(dict(**info, static_ratio=static_ratio, s0_arms=s0,
                                                     s0_comparisons={ref: s0_comparisons[ref] for ref in named},
                                                     s0_oracles={ref: s0_comparisons[ref] for ref in oracle_names}))
                    if start != "HEFT":
                        continue
                    heft_cells.append(info)
                    family_breakdown.append(dict(**key, comparator=MATCHED, **family_metrics(stats, cases[MATCHED])))
                    order_vs_assign = stats.paired_cases(rows, report.ORDER, report.ASSIGN, budget, traits, {})
                    ccr_cases = {ref: stats.partition(records, lambda case: case["ccr"])
                                 for ref, records in (*cases.items(), ("Order-EFT vs Assign-Local", order_vs_assign))}
                    for ccr in protocol["ccr"]:
                        ccr_arms = stats.arm_table([f for f in rows if f["ccr"] == ccr], (*arms, *oracle_names), budget)
                        ccr_cells.append(dict(**key, ccr=ccr,
                                              n_instances=len(ccr_cases[MATCHED][ccr]),
                                              savings_pct={arm: values["savings_pct"] for arm, values in ccr_arms.items()},
                                              comparisons={ref: stats.describe_rows(groups[ccr])
                                                           for ref, groups in ccr_cases.items()}))

    heft_starts = {(c["pool"], c["budget_ms"]): c["arms"] for c in multistart_cells if c["start"] == "HEFT"}
    for c in multistart_cells:
        ref = heft_starts[c["pool"], c["budget_ms"]]
        c["gain_vs_heft_start_pp"] = {arm: m["savings_pct"] - ref[arm]["savings_pct"] for arm, m in c["arms"].items()}
    dataset = {panel: {pool: dict(n_instances=len(cohort), n_topologies=stats.topology_count(cohort),
                                  real_topologies=stats.topology_count([f for f in cohort if f["kind"] == "real"]),
                                  synthetic_topologies=stats.topology_count([f for f in cohort if f["kind"] == "synthetic"]),
                                  task_min=min(f["tasks"] for f in cohort), task_max=max(f["tasks"] for f in cohort),
                                  real_families=len({f["family"] for f in cohort if f["kind"] == "real"}),
                                  synthetic_classes=len({f["family"] for f in cohort if f["kind"] == "synthetic"}),
                                  start_count=len(starts))
                       for pool in ("all", *POOLS)
                       for cohort in [[f for f in starts["HEFT"] if pool in ("all", f["pool"])]]}
               for panel, starts in panels.items()}
    frames = panels["scalar"]["HEFT"]
    core_path = BENCHMARK / "cpp_core" / "verification_post_ippts.json"
    core = read_json(core_path)
    held_graphs = {f["graph"] for f in frames if f["pool"] == POOLS[1]}
    dataset["historical_core_verification"] = dict(
        source=core_path.relative_to(BENCHMARK.parent).as_posix(),
        held_out_graphs=sorted(held_graphs.intersection(core["graphs"])),
        differing_outputs=core["differing_outputs"],
    )
    dataset["real_families"] = len({f["family"] for f in frames if f["kind"] == "real"})
    dataset["synthetic_structures"] = len({f["family"] for f in frames if f["kind"] == "synthetic"})
    dataset["task_range"] = [min(f["tasks"] for f in frames), max(f["tasks"] for f in frames)]
    ranked = [*multistart_cells, *(c for c in heft_cells if c["panel"] == "matrix")]
    return dict(schema_version=1, arms=arms, starts=list(STARTS), comparison_names=named, focus=focus,
                external_arms=report.EXTERNAL, budgets_ms=protocol["budgets_ms"], ccr=protocol["ccr"],
                q=protocol["q"], guard_ms=protocol["guard_ms"], bootstrap=boot, dataset=dataset, audit=audit,
                rank_summary=dict(first=sum(c["arms"][focus]["mean_rank"] == min(a["mean_rank"] for a in c["arms"].values())
                                            for c in ranked), total=len(ranked)),
                heft_cells=heft_cells, multistart_cells=multistart_cells, family_breakdown=family_breakdown,
                ccr_cells=ccr_cells, companion=companion_metrics())


def index(cells, *keys):
    return {tuple(c[key] for key in keys): c for c in cells}


def signed(value):
    return f"{value:+.3f}"


def interval(values):
    return "[" + ", ".join(map(signed, values)) + "]"


def wtl(result):
    return "/".join(str(result[key]) for key in ("wins", "ties", "losses"))


def p_value(result):
    formatted = f"{result['p']:.3g}"
    if "e" not in formatted:
        return formatted
    mantissa, exponent = formatted.split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def table(label, caption, columns, headings, rows, *, wide=True, padding=2.5, fixed=False):
    """Use page-bounded booktabs floats with no document-specific helpers."""
    def line(values):
        return " & ".join(str(value).replace("v6-CascadeILS", "CascadeILS")
                          .replace("v6-OrderLocalILS", "OrderLocalILS") for value in values) + r" \\"

    environment = "table*" if wide else "table"
    placement = "H" if fixed else "!tp" if wide else "!htbp"
    lines = [rf"\begin{{{environment}}}[{placement}]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize", rf"\setlength{{\tabcolsep}}{{{padding:g}pt}}",
             rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule"]
    lines.extend(line(row) for row in headings)
    lines.append(r"\midrule")
    lines.extend(row if isinstance(row, str) else line(row) for row in rows)
    lines.extend((r"\bottomrule", r"\end{tabular}", rf"\end{{{environment}}}", ""))
    return "\n".join(lines)


def make_tables(m):
    budgets = m["budgets_ms"]
    arms, focus = m["arms"], m["focus"]
    heft = index(m["heft_cells"], "panel", "pool", "budget_ms")
    starts = index(m["multistart_cells"], "pool", "start", "budget_ms")
    ccr = index(m["ccr_cells"], "panel", "pool", "budget_ms", "ccr")
    protocol_rows, detailed, supplement = [], [], []
    matrix_pools = tuple(("matrix", pool) for pool in POOLS)
    audited = 0
    for key in MAIN_PANELS:
        panel, pool = key
        cohort = m["dataset"][panel][pool]
        n_static = cohort["n_instances"] * cohort["start_count"]
        replays = n_static * (1 + len(arms) * len(budgets))
        audited += replays
        protocol_rows.append([cohort["n_topologies"], cohort["n_instances"],
                              f"{cohort['task_min']}--{cohort['task_max']}",
                              f"{cohort['real_families']} / {cohort['synthetic_classes']}",
                              cohort["start_count"], f"{replays:,} / {replays:,}"])
    assert audited == m["audit"]["audited"]
    benchmark = table("tab:benchmark", r"Benchmark and independent replay. The \VGraphs{} unique DAGs yielded "
                      r"\VAudited{}/\VAudited{} successful replays. The matrix cohort reuses scalar DAGs. "
                      "Families are real and classes are synthetic. Task counts include virtual tasks.", "lrrr",
                      [["", r"\multicolumn{2}{c}{Scalar}", "Matrix"], ["Metric", "Dev.", "Held-out", "Pooled"]],
                      zip(("DAGs", "Inputs", "Tasks", "Families / classes", "Starts", "Replay pass / total"),
                          *protocol_rows), wide=False)
    for label, cohorts in (("tab:heft", MAIN_PANELS), ("tab:heft:matrixpools", matrix_pools)):
        cells = [heft[*key, b] for key in cohorts for b in budgets]
        groups = [rf"\multicolumn{{{len(budgets)}}}{{c}}{{{COHORT_NAMES[key]} ({heft[*key, budgets[0]]['n_instances']})}}"
                  for key in cohorts]
        headings = [["", *groups], ["Arm", *(f"{c['budget_ms']} ms" for c in cells)]]
        def score_cell(cell, arm):
            scores = cell["arms"]
            rank = scores[arm]["mean_rank"]
            saving = scores[arm]["savings_pct"]
            rank_text, saving_text = f"{rank:.2f}", f"{saving:.3f}"
            if label == "tab:heft":
                if rank == min(score["mean_rank"] for score in scores.values()):
                    rank_text = rf"\textbf{{{rank_text}}}"
                if saving == max(score["savings_pct"] for score in scores.values()):
                    saving_text = rf"\textbf{{{saving_text}}}"
            return f"{rank_text} / {saving_text}"

        rows = [[a, *(score_cell(c, a) for c in cells)] for a in arms]
        caption = r"HEFT starts. Each cell gives mean makespan midrank / mean HEFT savings (\%). " \
                   "Cohort sizes in parentheses count scored instances."
        if label == "tab:heft":
            caption += " Bold marks the best rank and saving within each column."
        rendered = table(label, caption,
                         "l" + "r" * len(cells), headings, rows, wide=label=="tab:heft",
                         fixed=label!="tab:heft")
        if label == "tab:heft":
            heft_main = rendered
        else:
            detailed.append(rendered)

    for key, suffix in zip((*MAIN_PANELS, *matrix_pools), ("", ":heldout", ":matrix", ":matrixdev", ":matrixheld")):
        rows = []
        for b in budgets:
            if rows:
                rows.append(r"\addlinespace")
            cell = heft[*key, b]
            for ref, result in (*cell["comparisons"].items(), ("External oracle", cell["oracles"]["Best external"])):
                rows.append([b, ref, signed(result["mean_delta_pp"]), interval(result["ci95_pp"]), wtl(result),
                             p_value(result["wilcoxon_instance"]), p_value(result["wilcoxon_topology"])])
        draws = f"{m['bootstrap']['draws']:,}"
        detailed.append(table("tab:heft:paired" + suffix,
                               f"{COHORT_NAMES[key]} HEFT starts. Paired gains favor CascadeILS when positive "
                               f"(HEFT pp). Intervals use {draws} topology bootstrap draws. Unadjusted two-sided "
                               r"Wilcoxon $p$ values use instance differences and topology means. The external oracle "
                               "chooses the best external arm per instance after scoring.", "rlrcrrr",
                               [["ms", "Comparator", "Gain", r"95\% interval", "W/T/L",
                                 r"$p$ (instance)", r"$p$ (topology)"]], rows, wide=False, fixed=True))

    headings = [["", "", "", *(rf"\multicolumn{{4}}{{c}}{{{b} ms}}" for b in budgets),
                 r"\multicolumn{2}{c}{vs. Matched-ILS [95\% CI]}"],
                ["Pool", "Start", "Static ratio", *(["Rank", r"HEFT \%", r"$S_0$ \%", r"$\Delta$start"] * len(budgets)),
                 *(f"{b} ms" for b in budgets)]]
    rows = []
    for pool in POOLS:
        if rows:
            rows.append(r"\addlinespace")
        for start in m["starts"]:
            cells = [starts[pool, start, b] for b in budgets]
            values = [(f"{c['arms'][focus]['mean_rank']:.2f}", f"{c['arms'][focus]['savings_pct']:.3f}",
                       f"{c['s0_arms'][focus]['savings_pct']:.3f}",
                       signed(c["gain_vs_heft_start_pp"][focus])) for c in cells]
            pairs = [c["s0_comparisons"][MATCHED] for c in cells]
            rows.append(["Dev." if pool == POOLS[0] else "Held-out", start, f"{cells[0]['static_ratio']:.3f}",
                         *(v for group in values for v in group),
                         *(f"{signed(pair['mean_delta_pp'])} {interval(pair['ci95_pp'])}" for pair in pairs)])
    multistart = table("tab:multistart", r"CascadeILS on the scalar panel. Static ratio is mean $S_0$/HEFT. "
                       r"The HEFT and $S_0$ columns report mean savings (\%) on the two scales. "
                       r"$\Delta$start compares the same arm with its HEFT-start result in HEFT pp. Paired gains "
                       r"against Matched-ILS are in $S_0$ pp. Both PEFT intervals at the longer budget include zero.",
                       "llr" + "r" * (4 * len(budgets)) + "rr", headings, rows, padding=2)
    for start in m["starts"]:
        cells = [starts[pool, start, b] for pool in POOLS for b in budgets]
        headings = [["", rf"\multicolumn{{{len(budgets)}}}{{c}}{{Development}}",
                     rf"\multicolumn{{{len(budgets)}}}{{c}}{{Held-out}}"],
                    ["Arm", *(f"{c['budget_ms']} ms" for c in cells)]]
        rows = [[a, *(f"{c['arms'][a]['mean_rank']:.2f} / {c['arms'][a]['savings_pct']:.2f} / "
                      f"{c['s0_arms'][a]['savings_pct']:.2f}" for c in cells)] for a in arms]
        supplement.append(table(f"tab:multistart:{start.lower()}", f"Scalar {start} start. Each cell gives mean "
                                r"makespan midrank / HEFT savings (\%) / $S_0$ savings (\%).",
                                "l" + "r" * len(cells), headings, rows, wide=False, fixed=True))

    oracle_rows, savings_rows = [], []
    savings_arms = (focus, MATCHED, "v6-OrderLocalILS", "TwoStage-50/50", "Order-EFT", "Assign-Local",
                    "Best single operator")
    for key in MAIN_PANELS:
        if oracle_rows:
            oracle_rows.append(r"\addlinespace")
            savings_rows.append(r"\addlinespace")
        for b in budgets:
            for level in m["ccr"]:
                cell = ccr[*key, b, level]
                comparisons = cell["comparisons"]
                single = comparisons["Order-EFT vs Assign-Local"]
                oracle_rows.append([SHORT_COHORT_NAMES[key], b, f"{level:g}", signed(single["mean_delta_pp"]), wtl(single),
                                    *(signed(comparisons[a]["mean_delta_pp"])
                                      for a in ("Best single operator", "v6-OrderLocalILS", "Best external"))])
                savings_rows.append([SHORT_COHORT_NAMES[key], b, f"{level:g}",
                                     *(f"{cell['savings_pct'][arm]:.3f}" for arm in savings_arms)])
    oracle = table("tab:oracle", "HEFT starts by CCR. Gains are in HEFT pp. Order compares Order-EFT with "
                   "Assign-Local. CascadeILS is the focal arm for the last three columns. The single and external "
                   "oracles select the lowest makespan per instance from the two single operators and seven external "
                   "arms, respectively.", "lrrrrrrr", [["Cohort", "ms", "CCR", "Order gain", "Order W/T/L",
                                                        "Best single", "OrderLocalILS", "External oracle"]], oracle_rows)
    detailed.append(table("tab:oracle:savings", r"HEFT starts by CCR. Values are mean HEFT savings (\%). "
                            "Cascade, Matched, OrderLocal, TwoStage, Order, and Assign denote CascadeILS, Matched-ILS, "
                            "OrderLocalILS, TwoStage-50/50, Order-EFT, and Assign-Local. Best single takes the "
                            "per-instance minimum makespan of Order and Assign.", "lrrrrrrrrr",
                            [["Cohort", "ms", "CCR", "Cascade", "Matched", "OrderLocal", "TwoStage",
                              "Order", "Assign", "Best single"]], savings_rows, wide=False, fixed=True))
    cert = table("tab:certified", r"Earlier exact bounds, measured in percentage points of $H$. Cells report means "
                 r"or bounds on means. All $O$ values are closed. Open $S$ and $M$ bounds are retained.",
                 "lrrrrr", [["Cohort", "CCR", "Closed / all", "Order", "Map", "Joint"]],
                 [["Synth." if c["cohort"]=="Synthetic" else "Appl.", f"{c['ccr']:g}",
                   f"{c['closed']}/{c['n']}", *(f"{a:.2f}" if a==b else f"[{a:.2f}, {b:.2f}]"
                                               for a,b in (c[k] for k in ("order","map","joint")))]
                  for c in m["certificates"]], wide=False, padding=1.5)
    pocket = m["pocket"]
    fmt = lambda value: f"{value:.3f}" if value is not None else "--"
    pocket_tables = [table("tab:pocket:q", "Processor sensitivity on a fixed stratified holdout subset. Gain compares "
                           "each arm with Matched-ILS in HEFT pp. Intervals resample topologies.", "rrlrrrrr",
                           [["ms","$q$","Arm",r"Saving (\%)","Gain",r"95\% CI","Median eval.","Timeouts"]],
                           [[r["budget"],r["q"],r["arm"],fmt(r["saving"]),signed(r["delta"]),interval(r["ci"]),
                             f"{r['evaluated']:,.1f}",r["timeouts"]] for r in pocket["q"]], wide=False, fixed=True),
        table("tab:pocket:static", "Scalar constructor wall times (ms), including input preparation. Both "
              "communication strata are represented for every graph.", "lrrrr",
              [["Constructor","Calls","Median","95th percentile","Maximum"]],
              [[r["arm"],r["n"],fmt(r["median"]),fmt(r["p95"]),fmt(r["maximum"])] for r in pocket["static"]],
              wide=False, fixed=True),
        table("tab:pocket:e2e", r"End-to-end CascadeILS. Gain is MPEFT minus HEFT on the common HEFT savings "
              r"scale. Counts in the last two columns are HEFT / MPEFT.", "rrrrcrr",
              [["ms",r"HEFT (\%)",r"MPEFT (\%)","Gain",r"95\% CI","Timeouts","Late starts"]],
              [[r["budget"],fmt(r["heft"]["saving"]),fmt(r["mpeft"]["saving"]),signed(r["mpeft"]["delta"]),
                interval(r["mpeft"]["ci"]),*(f"{r['heft'][k]}/{r['mpeft'][k]}" for k in ("timeouts","late_starts"))]
               for r in pocket["e2e"]],wide=False,fixed=True),
        table("tab:pocket:pin", "Instrumented Pin descent by size match. Moves exclude the pinned task. "
              "Attempts include safely pruned candidates. Completed replays separately count candidates "
              "with a full assignment. Rates pool the attempts within each cell.","llrrrrrrrr",
              [["Match","Family","CCR","DAGs","Attempts","Accept.",r"Rate (\%)","Moves / accept.",
                "Moves / complete","Timeouts"]],
              [[r["matched"],r["family"],f"{r['ccr']:g}",r["n"],r["attempted"],r["accepted"],fmt(r["rate"]),
                fmt(r["changes"]),fmt(r["complete_changes"]),r["timeouts"]] for r in pocket["pin"]],
              wide=False,fixed=True)]
    return {"tab_benchmark_summary.tex": benchmark, "tab_heft_main.tex": heft_main,
            "tab_multistart.tex": multistart, "tab_oracle_ablation.tex": oracle,
            "tab_detailed_results.tex": "\n".join(detailed),
            "multistart_all_arms.tex": "\n".join(supplement), "tab_certified.tex":cert,
            "tab_pocket.tex":"\n".join(pocket_tables)}


def make_macros(m):
    """Document every alphabetic TeX command next to its generated definition."""
    rows = {}

    def add(name, value, scope):
        if not name.isascii() or not name.isalpha() or name in rows:
            raise ValueError(f"Invalid or duplicate macro name: {name}")
        safe = f"{value:,}" if isinstance(value, int) else str(value)
        rows[name] = (safe, scope)

    def math_text(value):
        return rf"\ensuremath{{{value}}}"

    def bounds(values, fmt=signed):
        return math_text(fmt(min(values))) + " to~" + math_text(fmt(max(values)))

    def ordered_pair(values):
        return math_text(r"\,/\,".join(map(signed, values)))

    def delta(result):
        return result["mean_delta_pp"]

    def gain_macros(base, result, scope):
        add(base + "Gain", math_text(signed(delta(result))), scope + " Mean gain (pp).")
        add(base + "Interval", math_text(interval(result["ci95_pp"])), scope + " 95% topology interval (pp).")

    low, high = m["budgets_ms"]
    budgets = (("Early", low), ("Late", high))
    focus, data, audit = m["focus"], m["dataset"], m["audit"]
    heft = index(m["heft_cells"], "panel", "pool", "budget_ms")
    starts = index(m["multistart_cells"], "pool", "start", "budget_ms")
    families = index(m["family_breakdown"], "panel", "pool", "budget_ms")
    main = [heft[*key, b] for key in MAIN_PANELS for b in (low, high)]
    ccr = index(m["ccr_cells"], "panel", "pool", "budget_ms", "ccr")
    low_ccr, high_ccr = m["ccr"]
    late_single_gains = [delta(ccr[*key, high, level]["comparisons"]["Best single operator"])
                         for key in MAIN_PANELS for level in m["ccr"]]
    add("VSingleOracleLateCCRRange", bounds(late_single_gains),
        "CascadeILS gain over the single-operator oracle at the longer budget across both CCR strata and all headline panels (HEFT pp).")
    for suffix, key in zip(("Dev", "Held", "Matrix"), MAIN_PANELS, strict=True):
        late_scores = heft[*key, high]["arms"]
        compared = (late_scores[focus], late_scores[MATCHED])
        assert compared[0]["evaluated_median"] < compared[1]["evaluated_median"]
        assert compared[0]["savings_pct"] > compared[1]["savings_pct"]
        add("VEvalPair" + suffix, "/".join(f"{score['evaluated_median']:,.1f}" for score in compared),
            "Median evaluated candidates, CascadeILS / Matched-ILS, HEFT start at the longer budget.")
    for suffix, level in (("Low", low_ccr), ("High", high_ccr)):
        pin_gains = [delta(ccr[*key, high, level]["comparisons"]["v6-OrderLocalILS"]) for key in MAIN_PANELS]
        add("VPinLate" + suffix + "Range", bounds(pin_gains),
            f"Range across headline cohorts of CascadeILS minus OrderLocalILS at CCR {level:g}, in HEFT pp.")
    for suffix, pool in zip(("Dev", "Held"), POOLS, strict=True):
        static = starts[pool, "MPEFT", high]["static_ratio"]
        add("VMpeftStaticGap" + suffix, math_text(signed(100 * (static - 1))),
            "MPEFT static makespan difference relative to HEFT (%).")
    ippts = [starts[pool, "IPPTS", high] for pool in POOLS]
    add("VIPPTSStaticGap", bounds([100 * (cell["static_ratio"] - 1) for cell in ippts]),
        "IPPTS initial excess makespan relative to static HEFT (%).")
    for suffix, arm in (("Assign", "Assign-Local"), ("LNS", "LNS"), ("VNS", "VNS"), ("RREGA", "RREGA"),
                        ("Cascade", focus)):
        add("VIPPTSLate" + suffix, bounds([cell["arms"][arm]["savings_pct"] for cell in ippts]),
            f"Range of mean savings against static HEFT for {arm}, IPPTS start at the longer budget (%).")
    # Use the six named competitors shown alongside the separate ablation and oracle.
    headline_refs = [ref for ref in m["comparison_names"] if ref != "v6-OrderLocalILS"]
    headline_pairs = [c["comparisons"][ref] for c in main for ref in headline_refs]
    assert all(pair["ci95_pp"][0] > 0 for pair in headline_pairs)
    p_values = sorted(pair["wilcoxon_topology"]["p"] for pair in headline_pairs)
    holm = max((len(p_values)-i)*p for i,p in enumerate(p_values))
    assert holm<.05
    add("VHolmMax",p_value({"p":holm}),"Largest Holm-adjusted topology signed-rank p value in the headline family.")
    add("VHolmFloor",p_value({"p":.05/len(p_values)}),"Most conservative Holm critical level at alpha 0.05.")
    largest_p = p_values[-1]
    exponent = math.floor(math.log10(largest_p))
    ceiling = (math.floor(largest_p / 10**exponent) + 1) * 10.0**exponent
    add("VHeadlinePairs", len(headline_pairs), "Headline tests against named comparators excluding the ablation.")
    add("VHeadlinePBound", p_value({"p": ceiling}), "Strict upper bound on headline topology Wilcoxon p values.")
    add("VExternalOracleDevLow",ordered_pair([delta(ccr["scalar",POOLS[0],b,low_ccr]["comparisons"]["Best external"])
                                              for b in (low,high)]),"Low-CCR scalar development gains over the retrospective external oracle.")
    for suffix,level in (("Low",low_ccr),("High",high_ccr)):
        pool_cells=[ccr[*key,high,level]["savings_pct"] for key in MAIN_PANELS]
        add("VLoopLate"+suffix,bounds([r["v6-OrderLocalILS"]-r["TwoStage-50/50"] for r in pool_cells]),
            "OrderLocalILS minus TwoStage-50/50 at the longer budget across headline panels (HEFT pp).")
    cert=m["certificates"]
    add("VCertSynthetic",sum(r["n"] for r in cert if r["cohort"]=="Synthetic"),"Archived synthetic certificates.")
    add("VCertApplication",sum(r["n"] for r in cert if r["cohort"]!="Synthetic"),"Archived application-derived configurations.")
    add("VCertApplicationClosed",sum(r["closed"] for r in cert if r["cohort"]!="Synthetic"),"Application cases with all certificates closed.")
    pocket=m["pocket"]
    hardware=pocket["hardware"]
    cpu=hardware["cpu"][0]
    add("VPocketCPU",cpu["Name"].replace("(R)","").replace("(TM)",""),"CPU reported by the companion measurement host.")
    add("VPocketCores",cpu["NumberOfCores"],"Physical core count.")
    add("VPocketThreads",cpu["NumberOfLogicalProcessors"],"Logical processor count.")
    add("VPocketMemory",f"{hardware['memory_bytes']/2**30:.1f}","OS-reported physical memory in GiB.")
    add("VPocketWindows",hardware["os"]["BuildNumber"],"Windows build on the measurement host.")
    add("VPocketCompiler",hardware["compiler"]["version"],"MSVC version verified against the archived benchmark build.")
    add("VPocketFlags",hardware["release_flags"],"CMake release flags shared by the two builds.")
    multistart=(STEP4/"multistart.inc").read_text(encoding="utf8")
    ga=(STEP4/"native/ga_search.inc").read_text(encoding="utf8")
    for name,pattern,source in (("VPopulationCap",r"constexpr Index cap = (\d+);",multistart),
                                ("VMpqCap",r"mpqga_search\(run, incumbent, (\d+)\);",ga),
                                ("VRregaPop",r"rrega_population_size = (\d+);",ga),
                                ("VRregaElite",r"rrega_elites = (\d+);",ga)):
        add(name,int(re.search(pattern,source)[1]),"Frozen population configuration.")
    add("VPocketSample",len(pocket["spec"]["sample"]),"DAGs used for processor sensitivity.")
    add("VPocketQ",", ".join(map(str,pocket["spec"]["q"])),"Processors tested in the sensitivity check.")
    q_gains=[r["delta"] for r in pocket["q"] if r["arm"]==focus]
    add("VPocketQRange",bounds(q_gains),"CascadeILS minus Matched-ILS across processor counts and budgets.")
    q_focus=[r for r in pocket["q"] if r["arm"]==focus]
    add("VPocketQPositive",sum(r["ci"][0]>0 for r in q_focus),"Processor cells with positive lower interval endpoint.")
    add("VPocketQCells",len(q_focus),"Processor count and budget cells.")
    add("VPocketQTimeouts",sum(r["timeouts"] for r in pocket["q"]),"Hard timeouts reverted to HEFT in processor sensitivity.")
    add("VPocketQCalls",pocket["calls"]["q"],"Number of processor-sensitivity calls.")
    for suffix,row in zip(("Early","Late"),pocket["e2e"],strict=True):
        r=row["mpeft"]
        add("VPocketEnd"+suffix,math_text(signed(r["delta"])+r"\;"+interval(r["ci"])),"End-to-end MPEFT minus HEFT, with topology interval.")
    for suffix,family in (("Cycles","cycles"),("Bwa","bwa"),("Rna","rnaseq")):
        matched="rnaseq" if family in ("cycles","rnaseq") else "bwa"
        pin=[r for r in pocket["pin"] if (r["matched"],r["family"])==(matched,family)]
        add("VPocketPinRate"+suffix," / ".join(f"{r['rate']:.3f}" if r['rate'] is not None else "--" for r in pin),
            "Pin acceptance (%) in increasing CCR order.")
    for name, key in zip(("Dev", "Held", "Matrix"), MAIN_PANELS, strict=True):
        add("VMatchedLateWTL" + name, wtl(heft[*key, high]["comparisons"][MATCHED]),
            "Instance wins/ties/losses against Matched-ILS at the longer budget.")
    matrix_pairs = [heft["matrix", pool, b]["comparisons"][ref]
                    for pool in POOLS for b in (low, high) for ref in headline_refs]
    add("VMatrixSplitPairs", len(matrix_pairs), "Named paired tests within matrix subcohorts.")
    add("VMatrixSplitPositive", sum(pair["ci95_pp"][0] > 0 for pair in matrix_pairs),
        "Matrix subcohort pairs with intervals strictly above zero.")
    scalar = data["scalar"]
    counts = [
        (("VGraphs",), scalar["all"]["n_topologies"], "Unique Step 4 topologies, with matrix graphs in the scalar inventory."),
        (("VDev", "VScalarDevTopologies"), scalar[POOLS[0]]["n_topologies"], "Scalar development topologies."),
        (("VHeld", "VScalarHeldTopologies"), scalar[POOLS[1]]["n_topologies"], "Scalar held-out topologies."),
        (("VMatrix", "VMatrixTopologies"), data["matrix"]["all"]["n_topologies"], "Matrix topologies."),
        (("VScalarDevInstances",), scalar[POOLS[0]]["n_instances"], "Scalar development topology/CCR instances."),
        (("VScalarHeldInstances",), scalar[POOLS[1]]["n_instances"], "Scalar held-out topology/CCR instances."),
        (("VMatrixInstances",), data["matrix"]["all"]["n_instances"], "Matrix topology/CCR instances."),
        (("VReal",), scalar["all"]["real_topologies"], "Real workflow topologies."),
        (("VSynthetic",), scalar["all"]["synthetic_topologies"], "Synthetic topologies."),
        (("VFamilies", "VRealFamilies"), data["real_families"], "Real workflow families."),
        (("VStructures", "VSyntheticStructures"), data["synthetic_structures"], "Synthetic structures."),
        (("VTaskMin",), data["task_range"][0], "Smallest topology by task count."),
        (("VTaskMax",), data["task_range"][1], "Largest topology by task count."),
        (("VArms",), len(m["arms"]), "Step 4 iterative arms."),
        (("VStarts",), len(m["starts"]), "Scalar construction methods."),
        (("VProcs",), m["q"], "Processors per instance."),
        (("VLowMs",), low, "Short wall-clock budget in ms."),
        (("VHighMs",), high, "Long wall-clock budget in ms."),
        (("VReserve",), m["guard_ms"], "Return reserve in ms."),
        (("VLowCCR",), f"{min(m['ccr']):g}", "Low communication-to-computation ratio."),
        (("VHighCCR",), f"{max(m['ccr']):g}", "High communication-to-computation ratio."),
        (("VAudited", "VAuditedSchedules"), audit["audited"], "Independently replayed schedules."),
        (("VIter", "VIterativeCalls"), audit["iter_calls"], "Audited iterative calls."),
        (("VStatic", "VStaticCalls"), audit["static_calls"], "Audited static calls."),
        (("VTimeout", "VHardTimeouts"), audit["hard_timeouts"], "Hard timeouts scored at the common start."),
        (("VMatrixTimeout",), sum(r["count"] for r in audit["hard_timeouts_by_arm"] if r["panel"] == "matrix"),
         "Matrix hard timeouts."),
        (("VRankFirst", "VRankWins"), m["rank_summary"]["first"], "Cells with CascadeILS attaining minimum mean rank."),
        (("VRankCells",), m["rank_summary"]["total"], "Reported rank cells including pooled and split matrix cohorts."),
        (("VBoot",), m["bootstrap"]["draws"], "Topology bootstrap replicates per interval."),
    ]
    for names, value, scope in counts:
        for name in names:
            add(name, value, scope)

    headline_scope = "Across both budgets in scalar development, scalar held-out, and pooled matrix HEFT starts."
    add("VHEFTSavingsRange", bounds([c["arms"][focus]["savings_pct"] for c in main], lambda x: f"{x:.3f}"),
        "CascadeILS mean HEFT savings (%). " + headline_scope)
    for label, ref in (("Matched", MATCHED), ("HGA", HGA), ("BRKGA", BRKGA), ("OrderLocal", "v6-OrderLocalILS")):
        scope = f"CascadeILS gain over {ref} (HEFT pp). " + headline_scope
        value = bounds([delta(c["comparisons"][ref]) for c in main])
        add("V" + label + "GainRange", value, scope)
        if label != "OrderLocal":
            add("V" + label + "Range", value, scope)
    for name, ref in (("External", "Best external"), ("Single", "Best single operator")):
        scope = f"CascadeILS gain over {ref} (HEFT pp). " + headline_scope
        add("V" + name + "OracleGainRange", bounds([delta(c["oracles"][ref]) for c in main]), scope)
    oracle_cells = [heft[*key, b] for key in MAIN_PANELS[1:] for _, b in budgets]
    add("VExtOracleRange", bounds([delta(c["oracles"]["Best external"]) for c in oracle_cells]),
        "CascadeILS gain over the external oracle in held-out scalar and pooled matrix HEFT starts, both budgets (HEFT pp).")
    ccr = index(m["ccr_cells"], "panel", "pool", "budget_ms", "ccr")
    for key, tag in zip(MAIN_PANELS, ("Dev", "Held", "Matrix")):
        values = [delta(ccr[*key, high, level]["comparisons"]["Best single operator"]) for level in sorted(m["ccr"])]
        add("VSingle" + tag, ordered_pair(values), f"CascadeILS gain over the best single operator in "
            f"{COHORT_NAMES[key]}, {high} ms, low / high CCR (HEFT pp).")

    mpeft, ippts, residual = [], [], []
    for tag, pool in zip(("Dev", "Held"), POOLS):
        for when, b in budgets:
            metric = starts[pool, "MPEFT", b]["gain_vs_heft_start_pp"][focus]
            recovery = starts[pool, "IPPTS", b]["s0_arms"][focus]["savings_pct"]
            mpeft.append(metric)
            ippts.append(recovery)
            residual.append(-starts[pool, "IPPTS", b]["gain_vs_heft_start_pp"][focus])
            add(f"VMPEFTGain{tag}{when}", math_text(signed(metric)), f"MPEFT vs HEFT start, {tag}, {b} ms (HEFT pp).")
            add(f"VIPPTSRecovery{tag}{when}", f"{recovery:.3f}", f"IPPTS start savings, {tag}, {b} ms (S0 %).")
        pair = starts[pool, "PEFT", high]["s0_comparisons"][MATCHED]
        scope = f"CascadeILS over Matched-ILS from PEFT, {tag}, {high} ms (S0 pp)."
        gain_macros(f"VPEFTLateSZero{tag}", pair, scope)
        add(f"VPEFTLate{tag}", math_text(signed(delta(pair))) + " " + math_text(interval(pair["ci95_pp"])), scope)
    for name in ("VMpeftRange", "VMPEFTGainRange"):
        add(name, bounds(mpeft), "Same CascadeILS arm from MPEFT vs HEFT, across scalar pools and budgets (HEFT pp).")
    for name in ("VIPPTSRecovery", "VIPPTSRecoveryRange"):
        add(name, bounds(ippts, lambda x: f"{x:.3f}"), "CascadeILS savings from the IPPTS start across scalar pools and budgets (S0 %).")
    add("VIPPTSResidual", bounds(residual, lambda x: f"{x:.3f}"), "IPPTS-start CascadeILS remaining makespan gap to HEFT-start CascadeILS (HEFT pp).")

    weak = ccr["scalar", POOLS[0], high, min(m["ccr"])]["comparisons"][MATCHED]
    add("VWeakLowComm", math_text(signed(delta(weak))), "Step 4 scalar development, late low-CCR CascadeILS gain over Matched-ILS (HEFT pp).")
    for tag, key in (("Dev", MAIN_PANELS[0]), ("Matrix", MAIN_PANELS[2])):
        cycles, real = [], []
        for when, b in budgets:
            cell = families[*key, b]
            cycles.append(delta(cell["real"]["families"]["cycles"]))
            real.append(f"{cell['real']['positive']}/{cell['real']['total']}")
            add("VCycles" + tag + when, math_text(signed(cycles[-1])), f"{COHORT_NAMES[key]} Cycles gain over Matched-ILS, {b} ms (HEFT pp).")
            for kind in ("real", "synthetic"):
                for sign in ("positive", "zero", "negative"):
                    add(f"V{tag}{kind.title()}{sign.title()}{when}", cell[kind][sign],
                        f"Count of {kind} groups with {sign} means vs Matched-ILS, {COHORT_NAMES[key]}, {b} ms.")
        add("VCycles" + tag, ordered_pair(cycles), f"Cycles gain over Matched-ILS, {COHORT_NAMES[key]}, early / late (HEFT pp).")
        add("VFamilyReal" + tag, " and ".join(real), f"Positive / total real families, {COHORT_NAMES[key]}, early and late.")
    synth = [(families[*key, b]["synthetic"]["positive"], families[*key, b]["synthetic"]["total"])
             for key in MAIN_PANELS for _, b in budgets]
    if len(set(synth)) != 1:
        raise ValueError("Synthetic direction alias requires a common result across headline HEFT cells")
    add("VSynthDirections", f"{synth[0][0]}/{synth[0][1]}", "Positive / total synthetic structures in each headline HEFT cell.")
    held = [pair for _, b in budgets for pair in heft["scalar", POOLS[1], b]["comparisons"].values()]
    add("VHeldPositiveIntervals", f"{sum(p['ci95_pp'][0] > 0 for p in held)}/{len(held)}",
        "Held-out scalar HEFT intervals wholly above zero among named comparisons across both budgets.")
    add("VHeldCoreChecks", len(data["historical_core_verification"]["held_out_graphs"]),
        "Step 4 held-out topologies included in historical C++/Python equivalence verification.")

    adapt = index(m["companion"]["adaptive"], "step", "panel", "budget_ms")
    for tag, step, panel in (("Dev", "3.2", "scalar"), ("Held", "3.3", "scalar"), ("Matrix", "3.3", "matrix")):
        scope = f"Step {step}, {panel}, at least 800 tasks. Adaptive gain over fixed CascadeILS (HEFT pp)."
        add("VAdaptive" + tag, ordered_pair([delta(adapt[step, panel, b]["large"]) for _, b in budgets]), scope + " Early / late.")
        for when, b in budgets:
            base = "Dev" if tag == "Dev" else f"{panel.title()}Large"
            large = adapt[step, panel, b]["large"]
            gain_macros(f"VAdaptive{base}{when}", large, f"{scope} {b} ms.")
            add(f"VAdaptive{tag}{when}", math_text(signed(delta(large))), f"{scope} {b} ms.")
            gain_macros(f"VAdaptive{tag}All{when}", adapt[step, panel, b]["all"], f"Step {step}, {panel}, all sizes, {b} ms.")
    shift = adapt["3.2", "scalar", high]["realized_pin_shift"]
    gain_macros("VAdaptiveLatePinShift", dict(shift, mean_delta_pp=shift["mean_pp"]),
                "Step 3.2 high minus low CCR actual pin allocation, percentage points of search time.")

    rrega = m["companion"]["rrega"]
    runs = rrega["runs"]
    companion_counts = (
        (("VRregaTasks",), rrega["graph"]["tasks"], "Pilot DAG tasks."),
        (("VRregaChildren", "VRREGAChildren"), sum(r["children"] for r in runs), "Completed children in the pilot trace."),
        (("VRregaWins", "VRREGAChildrenBeatHEFT"), sum(r["children_beat_heft"] for r in runs), "Children beating HEFT under original placement."),
        (("VRregaEftSample", "VRREGASameOrders"), sum(r["replays"]["eft"]["count"] for r in runs), "Sampled same-order replays."),
        (("VRregaEftShorter", "VRREGAEFTShorter"), sum(r["replays"]["eft"]["shorter"] for r in runs), "EFT replays improving original makespan."),
        (("VRregaEftWins", "VRREGAEFTBeatHEFT"), sum(r["replays"]["eft"]["better_than_heft"] for r in runs), "EFT replays beating static HEFT."),
        (("VRREGAFixedShorter",), sum(r["replays"]["fixed_heft_machine"]["shorter"] for r in runs), "Fixed-HEFT-machine replays improving original makespan."),
        (("VRREGAFixedBeatHEFT",), sum(r["replays"]["fixed_heft_machine"]["better_than_heft"] for r in runs), "Fixed-HEFT-machine replays beating static HEFT."),
    )
    for names, value, scope in companion_counts:
        for name in names:
            add(name, value, "RREGA development pilot companion only. " + scope)

    return "% Generated by scripts/build_v6_assets.py from audited Step 4 and companion source files.\n" + "".join(
        rf"\newcommand{{\{name}}}{{{value}}}" + f" % {scope}\n" for name, (value, scope) in sorted(rows.items()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--tables-only", action="store_true", help="generate macros, tables and metrics JSON without figures")
    args = cli.parse_args()
    output = args.output_dir.resolve()
    report = load_step4()
    snapshot = report.read_snapshot(STEP4)
    metrics = compute_metrics(report, *snapshot)
    from pocket_assets import certificate_summary, diagnostics
    metrics["certificates"] = certificate_summary()
    metrics["pocket"] = diagnostics()
    artifacts = {
        "metrics_macros.tex": make_macros(metrics),
        "metrics.json": json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        **{f"tables/{name}": content for name, content in make_tables(metrics).items()},
    }
    for name, content in artifacts.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {len(artifacts)} numerical assets to {output}")

    if not args.tables_only:
        from plot_v6_assets import plot_v6_assets

        figures = PAPER / "figures" if output == DEFAULT_OUTPUT else output / "figures"
        for path in plot_v6_assets(figures, run_dir=STEP4, snapshot=snapshot):
            print(path)


if __name__ == "__main__":
    main()
