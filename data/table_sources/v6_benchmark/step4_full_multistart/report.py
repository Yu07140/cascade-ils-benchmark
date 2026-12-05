"""Write the Step 4 report from the frozen protocol and independently audited journals."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from loader import HERE, V6, load


stats = load("_step4_stats", V6 / "bench_dev180" / "stats_report.py")
require = stats.require

CASCADE = "v6-CascadeILS"
ABLATION = "v6-OrderLocalILS"
TWO_STAGE = "TwoStage-50/50"
ORDER = "Order-EFT"
ASSIGN = "Assign-Local"
EXTERNAL = ("Matched-ILS", "MPQGA", "HGA-Ph2", "BRKGA-EFT-LS", "VNS", "LNS", "RREGA")
ILS_ARM = "Matched-ILS"
BEST_EXTERNAL = "Best external"
BEST_SINGLE = "Best single operator"
PANELS = {"scalar": {"HEFT", "PEFT", "IPPTS", "MPEFT"}, "matrix": {"HEFT"}}
POOLS = {"dev_pool": "Development", "strict_unseen_pool": "Held-out"}


def read_journal(path, protocol, rowmap, start, lanes, heft_rows, fingerprint):
    frames = {}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            digest.update(line)
            where = f"{path.name}:{line_no}"
            require(line.endswith(b"\n"), f"Uncommitted frame in {where}")
            frame = json.loads(line)
            graph, ccr = key = frame["graph"], frame["ccr"]
            require(graph in rowmap and ccr in protocol["ccr"] and key not in frames,
                    f"Unexpected or duplicate frame in {where}: {key}")
            row = rowmap[graph]
            require(all(frame[k] == row[k] for k in ("kind", "family", "tasks", "pool")),
                    f"Protocol metadata mismatch in {where}")
            seed = protocol["cost_seed"] + 1000 * row["seed_index"] + protocol["ccr"].index(ccr)
            require(frame["seed"] == seed, f"Seed mismatch in {where}")
            s0 = frame["start"]
            require(all(stats.nonnegative(value) and value > 0 for value in (s0, frame["heft"]))
                    and stats.nonnegative(frame["elapsed_seconds"]), f"Invalid start or timing in {where}")
            if start == "HEFT":
                require(s0 == frame["heft"], f"HEFT start mismatch in {where}")
            else:
                canonical = heft_rows[key]
                require(all(frame[k] == canonical[k] for k in ("heft", "seed", "input_sha256")),
                        f"Input or HEFT denominator changed across starts in {where}")

            calls = {stats.call_key(call): call for call in frame["calls"]}
            require(calls.keys() == lanes and len(frame["calls"]) == len(lanes), f"Call grid mismatch in {where}")
            start_schedule = frame.pop("start_schedule")
            start_order, _ = start_schedule
            for (arm, budget), call in calls.items():
                status, value, wall = call["status"], call["value"], call["wall_ms"]
                require(call["audit"] is True and stats.nonnegative(value) and 0 < value <= s0
                        and type(call["evaluated"]) is int and call["evaluated"] >= 0
                        and stats.nonnegative(wall), f"Invalid scored call in {where}: {arm}, {budget}")
                order, assignment = call.pop("schedule")
                require(arm != ASSIGN or order == start_order, f"Fixed order changed in {where}")
                if status == "hard_timeout":
                    require(value == s0 and [order, assignment] == start_schedule,
                            f"Invalid timeout fallback in {where}: {arm}, {budget}")
                else:
                    require(status == "ok" and wall <= budget, f"Invalid call status or time in {where}")
                call.pop("profile")
            frame["calls"] = calls
            frames[key] = frame
    require(digest.hexdigest() == fingerprint, f"Audit hash mismatch for {path.name}")
    require(len(frames) == len(rowmap) * len(protocol["ccr"]), f"Incomplete journal: {path.name}")
    return frames


def read_snapshot(run_dir):
    protocol_bytes = (run_dir / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    audit = json.loads((run_dir / "audit.json").read_bytes())
    require(audit["protocol_sha256"] == stats.sha256(protocol_bytes), "Audit protocol hash mismatch")
    require(protocol["panels"].keys() == PANELS.keys(), "Expected scalar and matrix panels")
    arms, budgets, ccrs = protocol["arms"], protocol["budgets_ms"], protocol["ccr"]
    require(len(arms) == 12 and set(arms) == {CASCADE, ABLATION, TWO_STAGE, ORDER, ASSIGN, *EXTERNAL},
            "Expected the 12 Step 4 arms")
    require(budgets and len(set(budgets)) == len(budgets) and all(b > 0 for b in budgets)
            and ccrs and len(set(ccrs)) == len(ccrs), "Invalid budget or CCR grid")
    lanes = {(arm, b) for arm in arms for b in budgets}
    journals = {f"{panel}_{start}.jsonl" for panel, starts in PANELS.items() for start in starts}
    require(audit["journals"].keys() == journals, "Audit journal inventory mismatch")

    panels, timeouts = {}, Counter()
    for panel, expected_starts in PANELS.items():
        spec = protocol["panels"][panel]
        starts = spec["starts"]
        require(len(starts) == len(expected_starts) and set(starts) == expected_starts,
                f"Start inventory mismatch: {panel}")
        rowmap = {row["id"]: row for row in spec["rows"]}
        require(len(rowmap) == len(spec["rows"]) and {row["pool"] for row in rowmap.values()} == POOLS.keys(),
                f"Invalid or missing cohort rows: {panel}")
        by_start = {}
        for start in ("HEFT", *(s for s in starts if s != "HEFT")):
            name = f"{panel}_{start}.jsonl"
            frames = read_journal(run_dir / name, protocol, rowmap, start, lanes,
                                  by_start.get("HEFT"), audit["journals"][name])
            by_start[start] = frames
            timeouts.update((panel, start, arm, b) for f in frames.values()
                            for (arm, b), call in f["calls"].items() if call["status"] == "hard_timeout")
        panels[panel] = {start: [frames[key] for key in sorted(frames)] for start, frames in by_start.items()}

    frames = [f for starts in panels.values() for rows in starts.values() for f in rows]
    static = len(frames)  # One construction per frame, including every matrix HEFT frame.
    iterative = sum(len(frame["calls"]) for frame in frames)
    require((static, iterative, static + iterative) == (audit["static_calls"], audit["iter_calls"], audit["audited"]),
            "Audit call counts disagree with the journals")
    timeout_rows = audit["hard_timeouts_by_arm"]
    reported = {(r["panel"], r["start"], r["arm"], r["budget_ms"]): r["count"] for r in timeout_rows}
    require(len(reported) == len(timeout_rows) and dict(timeouts) == reported
            and sum(timeouts.values()) == audit["hard_timeouts"], "Audit timeout counts disagree with the journals")
    seconds = math.fsum(f["elapsed_seconds"] for f in frames)
    require(math.isclose(seconds, audit["sum_instance_wall_seconds"], rel_tol=1e-8, abs_tol=1e-6)
            and stats.nonnegative(audit["independent_replay_wall_seconds"]), "Audit wall times disagree")
    return protocol, panels, audit


def with_comparators(frame, budget):
    calls = frame["calls"]
    return dict(frame, calls={**calls,
                             (BEST_EXTERNAL, budget): min((calls[a, budget] for a in EXTERNAL),
                                                          key=lambda c: c["value"]),
                             (BEST_SINGLE, budget): min((calls[a, budget] for a in (ORDER, ASSIGN)),
                                                        key=lambda c: c["value"])})


def samples(panel, frames):
    if panel == "matrix":
        yield "All", frames
    for pool, name in POOLS.items():
        yield name, [f for f in frames if f["pool"] == pool]


def markdown(protocol, panels, audit):
    boot = protocol["bootstrap"]
    draws, seed = boot["draws"], boot["seed"]
    require(type(draws) is int and draws > 0 and type(seed) is int and seed >= 0, "Invalid bootstrap settings")
    rng = np.random.default_rng(seed)
    lines = [
        "# Step 4 full multistart benchmark",
        "",
        *headlines(protocol, panels),
        "## Disclosure",
        "",
        "All methods in a paired comparison receive the same starting schedule and wall-clock budget. "
        "The common static construction is outside the iterative budget. Input packing and restoring the "
        "start are timed. Hard timeouts retain the current starting schedule and remain in every summary.",
        "",
        "Scalar communication tests HEFT, PEFT, IPPTS, and MPEFT on the development and held-out pools. "
        "The matrix panel uses HEFT and reports the pooled matrix set and each pool separately. The held-out "
        "cohort was used in Step 3.3 and in earlier constructor checks.",
        "",
        "Savings are 100 × (denominator − final makespan) / denominator. The two denominators are the "
        "same-input HEFT makespan and the current starting makespan (S0). HEFT-normalized savings can be "
        "negative from a non-HEFT start. Per-instance makespan midranks and win/tie/loss counts are shared "
        "by both denominators. Summaries weight instances equally.",
        "",
        "Paired gains are the comparator makespan minus the focal makespan, expressed in percentage points "
        f"of the stated denominator. Positive values favor the focal arm. Intervals use {draws:,} topology "
        f"bootstrap draws (seed {seed}), retaining the CCRs within each sampled topology. The two-sided "
        "Wilcoxon columns use instance differences and topology-mean differences. P values are unadjusted.",
        "",
        "The strongest named external arm is selected by mean HEFT-normalized savings at the same start, "
        "budget and cohort. Its paired intervals are descriptive after selection. The external oracle "
        "takes the per-instance minimum final makespan at the same start and budget among "
        f"{', '.join(EXTERNAL)}. Best single operator takes the per-instance minimum of Order-EFT and "
        "Assign-Local. Both use the observed winner after scoring for each instance.",
        "",
        "The CCR tables count which single-operator arm delivers the better makespan. Order-EFT can "
        "remap tasks during replay. Assign-Local holds the initial order fixed. The Cascade comparison "
        "with OrderLocalILS measures the difference between those two search arms under the same budget.",
        "",
    ]
    scalar = panels["scalar"]
    lines.extend(["## Scalar starts compared on the HEFT scale", ""])
    for pool, label in POOLS.items():
        lines.extend([f"### {label}", "",
                      "Static starts show mean makespan / HEFT. Search columns show the top arm by "
                      "mean HEFT-normalized savings and its difference from the same arm at a HEFT start.", ""])
        rows_out = []
        for start, frames in scalar.items():
            cohort = [f for f in frames if f["pool"] == pool]
            heft_cohort = [f for f in scalar["HEFT"] if f["pool"] == pool]
            initial_ratio = math.fsum(f["start"]/f["heft"] for f in cohort)/len(cohort)
            cells = []
            for b in protocol["budgets_ms"]:
                table = stats.arm_table(cohort, protocol["arms"], b)
                winner = max(table, key=lambda a: table[a]["savings_pct"])
                ref = stats.arm_table(heft_cohort, (winner,), b)[winner]["savings_pct"]
                saving = table[winner]["savings_pct"]
                cells.append(f"{winner}, {saving:.3f}% ({saving-ref:+.3f} pp)")
            rows_out.append([start, f"{initial_ratio:.3f}", *cells])
        stats.md_table(lines, ["Static start", "Static ratio", *(f"{b} ms" for b in protocol["budgets_ms"])], rows_out)

    for panel, by_start in panels.items():
        lines.extend([f"## {panel.capitalize()} panel", ""])
        for start, frames in by_start.items():
            lines.extend([f"### {start} start", ""])
            for sample, rows in samples(panel, frames):
                for budget in protocol["budgets_ms"]:
                    lines.extend([f"#### {sample} · {budget} ms", "",
                                  f"{len(rows):,} instances across {stats.topology_count(rows):,} topologies.", ""])
                    report_sample(lines, rows, protocol, budget, draws, rng)
    audit_section(lines, panels, audit)
    return "\n".join(lines) + "\n"


def headlines(protocol, panels):
    arms = protocol["arms"]
    scalar, matrix = (panels[name] for name in ("scalar", "matrix"))
    lines = ["## Main findings", ""]
    ranked = []
    for name, starts in panels.items():
        for rows in starts.values():
            for _, cohort in samples(name, rows):
                for b in protocol["budgets_ms"]:
                    metrics = stats.arm_table(cohort, arms, b)
                    ranked.append(min(arms, key=lambda a: metrics[a]["mean_rank"]) == CASCADE)
    lines.extend([f"CascadeILS led by mean rank in {sum(ranked)}/{len(ranked)} reported "
                  "cohort, start and budget cells.", ""])
    lines.append("HEFT starts, mean makespan savings and paired gains in HEFT percentage points.")
    lines.append("")
    main = [("Development scalar", [f for f in scalar["HEFT"] if f["pool"]=="dev_pool"]),
            ("Held-out scalar", [f for f in scalar["HEFT"] if f["pool"]=="strict_unseen_pool"]),
            ("Matrix", matrix["HEFT"])]
    rows_out = []
    for name, cohort in main:
        for b in protocol["budgets_ms"]:
            metrics = stats.arm_table(cohort, arms, b)
            focus = metrics[CASCADE]["savings_pct"]
            rows_out.append([name, b, f"{focus:.3f}",
                             *(f"{focus-metrics[a]['savings_pct']:+.3f}"
                               for a in (ILS_ARM, "HGA-Ph2", "BRKGA-EFT-LS"))])
    stats.md_table(lines, ["Cohort", "Budget (ms)", "CascadeILS savings (%)",
                          "vs. Matched-ILS", "vs. HGA-Ph2", "vs. BRKGA-EFT-LS"], rows_out)
    return lines


def report_sample(lines, frames, protocol, budget, draws, rng):
    heft_rows = [with_comparators(f, budget) for f in frames]
    start_rows = [dict(f, heft=f["start"]) for f in heft_rows]
    normalizations = (("HEFT", heft_rows), ("S0", start_rows))
    traits = {f["graph"]: {} for f in frames}
    arms = protocol["arms"]
    heft, s0 = (stats.arm_table(rows, arms, budget) for _, rows in normalizations)
    stats.md_table(lines, ["Arm", "Mean rank", "Mean HEFT savings (%)", "Median HEFT savings (%)",
                          "Mean S0 savings (%)", "Median S0 savings (%)", "Median evaluated"], [
        [a, stats.formatted(heft[a]["mean_rank"], 2), stats.formatted(heft[a]["savings_pct"]),
         stats.formatted(100 * (1 - heft[a]["median_ratio"])), stats.formatted(s0[a]["savings_pct"]),
         stats.formatted(100 * (1 - s0[a]["median_ratio"])), f"{heft[a]['evaluated_median']:g}"]
        for a in sorted(arms, key=lambda a: heft[a]["mean_rank"])
    ])

    strongest = max(EXTERNAL, key=lambda a: heft[a]["savings_pct"])
    pairs = []
    for ref in dict.fromkeys((strongest, "HGA-Ph2", "BRKGA-EFT-LS", BEST_EXTERNAL, TWO_STAGE, ORDER, ASSIGN)):
        pair_seed = rng.integers(0, 2**63)
        for denominator, rows in normalizations:
            cases = stats.paired_cases(rows, CASCADE, ref, budget, traits, {})
            result = stats.comparison(cases, draws, np.random.default_rng(pair_seed))
            pairs.append([ref, denominator, stats.signed(result["mean_delta_pp"]),
                          stats.ci_text(result["ci95_pp"]), stats.wtl(result),
                          stats.p_text(result["wilcoxon_instance"]), stats.p_text(result["wilcoxon_topology"])])
    lines.extend([f"**{CASCADE} paired comparisons**", "",
                  f"The strongest named external arm in this cohort is {strongest}.", ""])
    stats.md_table(lines, ["Comparator", "Denominator", "Gain (pp)", "95% topology interval",
                          "W/T/L", "p (instance)", "p (topology)"], pairs)

    ccr_results = []
    for focus, ref in ((ORDER, ASSIGN), (CASCADE, ORDER), (CASCADE, ASSIGN),
                       (CASCADE, BEST_SINGLE), (CASCADE, ABLATION)):
        cases_by_ccr = [stats.partition(stats.paired_cases(rows, focus, ref, budget, traits, {}), lambda r: r["ccr"])
                        for _, rows in normalizations]
        for ccr in protocol["ccr"]:
            he, s0 = (stats.describe_rows(cases[ccr]) for cases in cases_by_ccr)
            ccr_results.append([f"{ccr:g}", focus, ref, he["n"], stats.wtl(he),
                                stats.signed(he["mean_delta_pp"]), stats.signed(s0["mean_delta_pp"])])
    lines.extend(["**Single-operator outcomes and Cascade gain by CCR**", ""])
    stats.md_table(lines, ["CCR", "Focal arm", "Comparator", "Instances", "W/T/L", "HEFT gain (pp)",
                          "S0 gain (pp)"], ccr_results)


def audit_section(lines, panels, audit):
    lines.extend(["## Independent replay audit", "",
                  f"{audit['audited']:,} audited schedules include {audit['iter_calls']:,} iterative calls and "
                  f"{audit['static_calls']:,} static starts, including the {len(panels['matrix']['HEFT']):,} "
                  f"matrix HEFT constructions. Hard timeouts total {audit['hard_timeouts']:,}.", "",
                  f"Summed instance wall time was {audit['sum_instance_wall_seconds']:,.2f} s. "
                  f"Independent replay took {audit['independent_replay_wall_seconds']:,.2f} s.", ""])
    stats.md_table(lines, ["Panel", "Start", "Static calls", "Iterative calls"], [
        [panel, start, f"{len(rows):,}", f"{sum(len(f['calls']) for f in rows):,}"]
        for panel, starts in panels.items() for start, rows in starts.items()
    ])
    if audit["hard_timeouts_by_arm"]:
        stats.md_table(lines, ["Panel", "Start", "Arm", "Budget (ms)", "Hard timeouts"], [
            [r["panel"], r["start"], r["arm"], r["budget_ms"], r["count"]]
            for r in audit["hard_timeouts_by_arm"]
        ])
    stats.md_table(lines, ["Source", "SHA-256"], [
        ["[protocol.json](protocol.json)", f"`{audit['protocol_sha256']}`"],
        *([f"[{name}]({name})", f"`{digest}`"] for name, digest in sorted(audit["journals"].items())),
    ])
    lines.append("[Independent replay audit](audit.json) · [Baseline specifications](baseline_specs_step4.md)")


def smoke_section(run_dir):
    path = run_dir / "smoke_audit.json"
    evidence = json.loads(path.read_bytes())
    require(evidence["gate_passed"], "No passing smoke gate for the formal run")
    lines = ["", "## Development-only acceptance", "",
             f"The passing smoke replayed {evidence['audited']:,} schedules with "
             f"{evidence['hard_timeouts']} hard timeouts.", ""]
    stats.md_table(lines, ["Arm", "Budget (ms)", "Starts improved", "Completed a generation",
                          "Runs improved by offspring"], [
        [e["arm"], e["budget_ms"], e["improved_starts"], e["completed_generation"],
         e["improved_after_initialization"]] for e in evidence["new_arms"]
    ])
    archived = sorted(run_dir.glob("smoke_attempt_*/smoke_audit.json"))
    for attempt in archived:
        record = json.loads(attempt.read_bytes())
        require(record["protocol_sha256"] == evidence["protocol_sha256"], "Smoke protocol drift")
        lines.extend([f"Archived [{attempt.parent.name}]({attempt.relative_to(run_dir).as_posix()}) "
                      f"replayed {record['audited']:,} schedules and recorded {record['hard_timeouts']} "
                      "hard timeouts. A fresh smoke used the same protocol and binary.", ""])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=HERE, help="directory containing the protocol and audited journals")
    args = parser.parse_args()
    try:
        protocol, panels, audit = read_snapshot(args.run_dir)
        output = args.run_dir / "REPORT.md"
        stats.atomic_text(output, markdown(protocol, panels, audit) + smoke_section(args.run_dir))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"report: {exc}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
