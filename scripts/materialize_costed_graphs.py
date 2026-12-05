"""Export the frozen integer cost matrices and verify the experimental input digests."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from run_benchmark import load_dag, make_instance


def cases():
    protocol = json.loads((ROOT / "dags/protocol.json").read_bytes())
    expected = json.loads((ROOT / "data/input_hashes.json").read_bytes())
    for panel, settings in protocol["panels"].items():
        for row in settings["rows"]:
            graph = load_dag(ROOT / row["file"], row)
            group = "matrix" if panel == "matrix" else (
                "scalar_dev" if row["pool"] == "dev_pool" else "scalar_heldout")
            for ccr in protocol["ccr"]:
                key = f"{panel}/{row['id']}/{ccr}"
                yield key, group, graph, ccr, protocol, settings, expected[key]


def materialize(case):
    key, _, graph, ccr, protocol, settings, expected = case
    instance = make_instance(graph, q=protocol["q"], ccr=ccr, mode=protocol["speed"],
                             seed=protocol["cost_seed"], model=settings["model"])
    if instance["input_sha256"] != expected:
        raise ValueError(f"Cost matrix checksum mismatch: {key}")
    return dict(instance, id=graph["id"], virtual=graph["virtual"], ccr=ccr,
                cost_model=settings["model"], cost_seed=protocol["cost_seed"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "data/costed_graphs")
    cli.add_argument("--limit", type=int, help="Maximum graphs with costs per panel")
    cli.add_argument("--archive", type=Path, help="Write a single ZIP instead of loose files")
    args = cli.parse_args()
    if args.limit is not None and args.limit < 1:
        cli.error("--limit must be positive")
    from collections import Counter
    from contextlib import nullcontext
    counts = Counter()
    if args.archive:
        args.archive.parent.mkdir(parents=True, exist_ok=True)
    target = ZipFile(args.archive, "x", ZIP_DEFLATED, compresslevel=6) if args.archive else nullcontext()
    largest = 0
    with target as archive:
        for case in cases():
            _, group, graph, ccr, *_ = case
            if args.limit and counts[group] >= args.limit:
                continue
            raw = json.dumps(materialize(case), separators=(",", ":")).encode() + b"\n"
            largest = max(largest, len(raw))
            name = f"{group}/{graph['id']}_ccr{ccr}.json"
            if archive:
                archive.writestr(name, raw)
            else:
                dest = args.output / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
            counts[group] += 1
    if args.limit is None and dict(counts) != dict(scalar_dev=360, scalar_heldout=120, matrix=240):
        raise ValueError(f"Incomplete panel: {counts}")
    print(f"Verified {dict(counts)}. Largest JSON: {largest:,} bytes.")
    if args.archive:
        print(f"{args.archive}: {args.archive.stat().st_size:,} compressed bytes")


if __name__ == "__main__":
    main()
