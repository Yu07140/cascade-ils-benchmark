"""Download WfInstances at the pinned revision and reproduce the frozen topology bytes."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from topology import normalize, parse


def acquire(row, source):
    if source is None:
        with urlopen(row["download_url"], timeout=60) as response:
            return response.read()
    raw = (source / row["upstream_path"]).read_bytes()
    if sha256(raw).hexdigest() == row["raw_sha256"]:
        return raw
    # Git on Windows may check out LF text as CRLF. Read the original blob.
    return subprocess.check_output(["git", "-C", str(source), "cat-file", "blob",
                                    row["commit"] + ":" + row["upstream_path"]])


def verify_conversion(path, row):
    n, edges, _ = parse(path)
    graph, _ = normalize(n, edges, with_virtual=True)
    graph.update(id=row["id"], source=row["upstream_path"])
    payload = json.dumps(graph, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    raw = (payload + "\r\n").encode("utf-8")
    archived = ROOT / "dags/real" / (row["id"] + ".json")
    if sha256(raw).hexdigest() != row["normalized_sha256"] or raw != archived.read_bytes():
        raise ValueError(f"Normalized graph differs: {row['id']}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--force", action="store_true")
    cli.add_argument("--verify-conversion", action="store_true")
    cli.add_argument("--from-dir", type=Path, help="Read the pinned local WfInstances archive")
    args = cli.parse_args()
    if args.limit is not None and args.limit < 1:
        cli.error("--limit must be positive")
    with (ROOT / "data/real_workflows_120.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))[:args.limit]
    reused = 0
    for row in rows:
        dest = ROOT / "data/raw_wfinstances" / row["upstream_path"]
        if not args.force and dest.exists() and sha256(dest.read_bytes()).hexdigest() == row["raw_sha256"]:
            reused += 1
        else:
            raw = acquire(row, args.from_dir)
            if sha256(raw).hexdigest() != row["raw_sha256"]:
                raise ValueError(f"Raw file differs: {row['upstream_path']}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, delete=False) as file:
                file.write(raw)
                tmp = Path(file.name)
            try:
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
        if args.verify_conversion:
            verify_conversion(dest, row)
    print(f"Verified {len(rows)} raw files ({reused} cached).")
    if args.verify_conversion:
        print(f"Verified {len(rows)} byte-identical normalized DAGs.")


if __name__ == "__main__":
    main()
