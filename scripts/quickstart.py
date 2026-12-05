"""Run five small frozen DAGs and replay each schedule independently."""
from argparse import ArgumentParser
import json
from build_core import build
from materialize_costed_graphs import ROOT
from run_benchmark import Native, audit, load_dag, make_instance


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--budget-ms", type=int, default=100)
    cli.add_argument("--ccr", type=float, choices=(0.5, 5.0), default=0.5)
    cli.add_argument("--seed", type=int, default=1)
    args = cli.parse_args()
    if args.budget_ms <= 5:
        cli.error("The budget must exceed the 5 ms return reserve.")
    protocol = json.loads((ROOT / "dags/protocol.json").read_bytes())
    hashes = json.loads((ROOT / "data/input_hashes.json").read_bytes())
    panel = protocol["panels"]["scalar"]
    rows = sorted(panel["rows"], key=lambda r: (r["tasks"], r["id"]))
    picked = [r for r in rows if r["kind"] == "real"][:2] + [r for r in rows if r["kind"] == "synthetic"][::20][:3]
    engine = Native(build())
    print("Graph                                        HEFT    CascadeILS   Matched-ILS")
    for row in picked:
        graph = load_dag(ROOT / row["file"], row)
        x = make_instance(graph, q=protocol["q"], ccr=args.ccr, mode=protocol["speed"],
                          seed=protocol["cost_seed"], model=panel["model"])
        if x["input_sha256"] != hashes[f"scalar/{row['id']}/{protocol['ccr'][protocol['ccr'].index(args.ccr)]}"]:
            raise ValueError(f"Input differs: {row['id']}")
        initial, _ = engine.construct(x, "HEFT", args.seed)
        values = [audit(x, initial)]
        for arm in ["v6-CascadeILS", "Matched-ILS"]:
            schedule, _, _, _ = engine.search(x, initial, arm, args.budget_ms, 5, args.seed)
            values.append(audit(x, schedule))
        print(f"{row['id']:<38} {values[0]:>10} {values[1]:>12} {values[2]:>12}")
    print("All 15 schedules passed independent replay. Values are makespans in ticks.")


if __name__ == "__main__":
    main()
