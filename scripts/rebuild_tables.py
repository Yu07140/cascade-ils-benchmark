"""Rebuild v7 tables from frozen journals and optionally compare them with the manuscript."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from v7_tables import compute_closure, compute_seed_stats, exact_table, multi_table


def load(phase):
    spec = json.loads((ROOT / "data/protocols" / (phase + ".json")).read_bytes())
    seal = json.loads((ROOT / "data/protocols" / (phase + "_complete.json")).read_bytes())
    digest = sha256()
    rows, seen, statuses = [], set(), Counter()
    lanes = {(a, b) for a in spec["arms"] for b in spec["budgets"]}
    with gzip.open(ROOT / "data/journals" / (phase + ".jsonl.gz"), "rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            key = row["key"], row["seed"]
            calls = row.pop("calls")
            assert key not in seen and key[1] in spec["seeds"]
            assert len(calls) == len(lanes) and {(c["arm"], c["budget_ms"]) for c in calls} == lanes
            seen.add(key)
            for call in calls:
                assert call["audit"] and 0 < call["value"] <= row["H"]
                if call["status"] == "hard_timeout":
                    assert call["value"] == row["H"] and call["schedule"] == row["start"]
                else:
                    assert call["status"] == "ok" and call["wall_ms"] <= call["budget_ms"]
                statuses[call["status"]] += 1
                rows.append((row, {k: call[k] for k in ("arm", "budget_ms", "value")}))
            del row["start"]
    assert (digest.hexdigest(), len(seen), len(rows), dict(statuses)) == (
        seal["journal_sha256"], seal["blocks"], seal["replay_passed"], seal["statuses"])
    return rows, spec


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "build/tables")
    cli.add_argument("--check-against", type=Path, default=ROOT / "data/manuscript")
    args = cli.parse_args()
    exact, exact_spec = load("exact")
    multi, multi_spec = load("multiseed")
    tables = {
        "table_smo_closure.tex": exact_table(compute_closure(exact), exact_spec["arms"]),
        "table_multiseed.tex": multi_table(compute_seed_stats(multi, multi_spec), multi_spec["arms"]),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        expected = (args.check_against / name).read_text(encoding="utf8")
        assert content == expected, name
        (args.output / name).write_text(content, encoding="utf8", newline="\n")
        print(f"{name}: matches manuscript")
    print(f"{len(exact):,} exact and {len(multi):,} repeated-seed calls verified against seals.")


if __name__ == "__main__":
    main()
