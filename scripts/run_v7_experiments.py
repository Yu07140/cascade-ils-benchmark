"""Repeat the v7 exact-gap or five-seed searches with independently replayed schedules."""
import argparse
import gzip
import json
from pathlib import Path
import random
from time import perf_counter

from build_core import build
from materialize_costed_graphs import ROOT, cases, materialize
from run_benchmark import Native, audit


def inputs(phase, engine):
    if phase == "exact":
        with gzip.open(ROOT / "data/exact/instances.jsonl.gz", "rt", encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                yield tuple(row[k] for k in ("key", "cohort", "ccr", "instance", "start", "bounds"))
        return
    for case in cases():
        key, panel, _, ccr, *_ = case
        cohort = {"matrix": "Matrix", "scalar_dev": "Development", "scalar_heldout": "Held-out"}[panel]
        instance = materialize(case)
        start, _ = engine.construct(instance, "HEFT", 1)
        yield key, cohort, ccr, instance, start, {}


def packed(schedule):
    return [schedule["order"], schedule["assignment"]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("exact", "multiseed"))
    cli.add_argument("--output", type=Path)
    cli.add_argument("--limit", type=int, help="Stop after this many new input/seed blocks")
    args = cli.parse_args()
    spec = json.loads((ROOT / "data/protocols" / (args.phase + ".json")).read_bytes())
    out = args.output or ROOT / "results" / (args.phase + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a+", encoding="utf8", newline="\n") as journal:
        journal.seek(0)
        previous = {(r["key"], r["seed"]) for r in map(json.loads, journal)}
        if len(previous) == (268 if args.phase == "exact" else 3600):
            print(f"All blocks already present in {out}")
            return
        engine = Native(build())
        added = 0
        for key, cohort, ccr, x, start, bounds in inputs(args.phase, engine):
            h = audit(x, start)
            for seed in spec["seeds"]:
                if (key, seed) in previous:
                    continue
                began = perf_counter()
                lanes = [(arm, b) for arm in spec["arms"] for b in spec["budgets"]]
                random.Random(f"{key}/{seed}/v7").shuffle(lanes)
                calls = []
                for arm, budget in lanes:
                    sol, ms, late, evaluated = engine.search(x, start, arm, budget, spec["reserve_ms"], seed)
                    value = audit(x, sol, start["order"] if arm == "Assign-Local" else None)
                    if not (bounds.get("O", [0])[0] <= value <= h):
                        raise ValueError(f"Invalid makespan on {key}: {value}")
                    calls.append(dict(arm=arm, budget_ms=budget, status="hard_timeout" if late else "ok",
                                      wall_ms=ms, evaluated=evaluated, value=value, audit=True, schedule=packed(sol)))
                row = dict(key=key, cohort=cohort, ccr=ccr, seed=seed, H=h, bounds=bounds,
                           start=packed(start), calls=calls, elapsed_s=perf_counter() - began)
                journal.write(json.dumps(row, separators=(",", ":")) + "\n")
                journal.flush()
                added += 1
                if added == 1 or added % 20 == 0:
                    print(f"{len(previous) + added} verified blocks in {out}", flush=True)
                if args.limit and added >= args.limit:
                    return


if __name__ == "__main__":
    main()
