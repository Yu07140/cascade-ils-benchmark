"""Run the frozen C++17 search on selected benchmark topologies."""
from argparse import ArgumentParser
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import numpy as np

from cost_models import make_instance
from replay import audit


ROOT = Path(__file__).resolve().parents[1]
STARTS = {"HEFT": 0, "PEFT": 11, "IPPTS": 12, "MPEFT": 1}
ARMS = {
    "v6-CascadeILS": 17, "v6-OrderLocalILS": 16, "TwoStage-50/50": 10,
    "Order-EFT": 7, "Assign-Local": 8, "Matched-ILS": 2, "MPQGA": 15,
    "HGA-Ph2": 18, "BRKGA-EFT-LS": 19, "VNS": 13, "LNS": 14, "RREGA": 6,
}
I32, I64, U64, PTR = ct.c_int32, ct.c_int64, ct.c_uint64, ct.c_void_p
MS = 1_000_000


class Output(ct.Structure):
    _fields_ = [(key, PTR) for key in ("order", "assignment", "starts", "finishes")] + [("value", I64)]


class Stats(ct.Structure):
    _fields_ = [(key, U64) for key in ("evaluated", "accepted", "iterations")] + [
        (key, I64) for key in ("wall_ns", "init_ns", "eval_ns")
    ]


def buffers(n):
    arrays = [np.empty(n, dtype=dtype) for dtype in (np.int32, np.int32, np.int64, np.int64)]
    return arrays, Output(*(x.ctypes.data for x in arrays), 0)


def schedule(arrays, out):
    keys = ("order", "assignment", "starts", "finishes")
    return dict(zip(keys, (x.tolist() for x in arrays), strict=True), makespan_units=out.value)


class Native:
    def __init__(self, library):
        self.dll = ct.CDLL(str(library.resolve()))
        signatures = {
            "create_instance": (PTR, I32, I32, I32, PTR, PTR, PTR),
            "destroy_instance": (None, PTR),
            "tournament_solve": (I32, PTR, I32, U64, I64, ct.POINTER(Output), ct.POINTER(Output), ct.POINTER(Stats)),
            "tournament_multistart": (I32, PTR, I32, U64, I64, PTR, PTR,
                                      ct.POINTER(Output), ct.POINTER(Stats), ct.POINTER(U64)),
        }
        for name, (result, *args) in signatures.items():
            fn = getattr(self.dll, name)
            fn.restype, fn.argtypes = result, args

    @contextmanager
    def instance(self, x):
        edges = np.ascontiguousarray(x["edges"], dtype=np.int32)
        work = np.ascontiguousarray(x["w"], dtype=np.int64)
        comm = np.ascontiguousarray(x["c"], dtype=np.int64)
        handle = self.dll.create_instance(x["n"], x["q"], len(edges),
                                          edges.ctypes.data, work.ctypes.data, comm.ctypes.data)
        if not handle:
            raise ValueError("Native engine rejected the input")
        try:
            yield handle
        finally:
            self.dll.destroy_instance(handle)

    def construct(self, x, start, seed):
        arrays, out = buffers(x["n"])
        heft_arrays, heft = buffers(x["n"])
        stats = Stats()
        with self.instance(x) as handle:
            status = self.dll.tournament_solve(handle, STARTS[start], seed, 5000 * MS,
                                               ct.byref(out), ct.byref(heft), ct.byref(stats))
        if status:
            raise RuntimeError(f"Constructor {start} returned native status {status}")
        return schedule(arrays, out), schedule(heft_arrays, heft)

    def search(self, x, start, arm, budget, guard, seed):
        begin = perf_counter_ns()
        with self.instance(x) as handle:
            arrays, out = buffers(x["n"])
            order = np.ascontiguousarray(start["order"], dtype=np.int32)
            assign = np.ascontiguousarray(start["assignment"], dtype=np.int32)
            stats, evolution = Stats(), U64()
            remaining = max(0, begin + (budget - guard) * MS - perf_counter_ns())
            status = self.dll.tournament_multistart(
                handle, ARMS[arm], seed, remaining, order.ctypes.data, assign.ctypes.data,
                ct.byref(out), ct.byref(stats), ct.byref(evolution)
            )
            if status:
                raise RuntimeError(f"{arm} returned native status {status}")
            result = schedule(arrays, out)
            elapsed = perf_counter_ns() - begin
        if result["makespan_units"] > start["makespan_units"]:
            raise ValueError(f"{arm} lost the starting schedule")
        timed_out = elapsed > budget * MS
        return start if timed_out else result, elapsed / MS, timed_out, stats.evaluated


def load_dag(path, row):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != row["graph_sha256"]:
        raise ValueError(f"Frozen DAG checksum differs: {path}")
    graph = json.loads(raw)
    if (graph["id"], graph["n"]) != (row["id"], row["n"]):
        raise ValueError(f"Frozen DAG identity differs: {path}")
    return graph


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, help="Frozen DAG JSON or directory of frozen DAGs")
    cli.add_argument("--library", type=Path, required=True, help="CMake-built dag_core shared library")
    cli.add_argument("--panel", choices=("scalar", "matrix"), default="scalar")
    cli.add_argument("--start", choices=[*STARTS, "all"], default="HEFT")
    cli.add_argument("--method", choices=[*ARMS, "all"], default="v6-CascadeILS")
    cli.add_argument("--budget-ms", type=int, choices=(100, 500))
    cli.add_argument("--ccr", type=float, choices=(0.5, 5.0))
    cli.add_argument("--output", type=Path, help="Write a new JSONL file instead of standard output")
    args = cli.parse_args()
    protocol = json.loads((ROOT / "dags/protocol.json").read_bytes())
    panel = protocol["panels"][args.panel]
    starts = panel["starts"] if args.start == "all" else [args.start]
    if any(start not in panel["starts"] for start in starts):
        cli.error("The matrix panel uses HEFT starts only")
    if not args.input.exists():
        cli.error("The input path does not exist")
    root = args.input.resolve()
    rows = [(row, ROOT / row["file"]) for row in panel["rows"]]
    selected = [(r, p) for r, p in rows if p == root or (root.is_dir() and p.is_relative_to(root))]
    if not selected and root.is_file():
        selected = [(r, root) for r, p in rows if p.name == root.name]
    if not selected:
        cli.error("No selected DAGs are in this panel")
    methods = protocol["arms"] if args.method == "all" else [args.method]
    budgets = [args.budget_ms] if args.budget_ms else protocol["budgets_ms"]
    ccrs = [args.ccr] if args.ccr is not None else protocol["ccr"]
    native = Native(args.library)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.open("x", encoding="utf-8") if args.output else open(sys.stdout.fileno(), "w", encoding="utf-8", closefd=False)) as stream:
        for row, path in selected:
            graph = load_dag(path, row)
            for ccr in ccrs:
                x = make_instance(graph, q=protocol["q"], ccr=ccr, mode=protocol["speed"],
                                  seed=protocol["cost_seed"], model=panel["model"])
                seed = protocol["cost_seed"] + 1000 * row["seed_index"] + protocol["ccr"].index(ccr)
                for name in starts:
                    initial, heft = native.construct(x, name, seed)
                    audit(x, initial)
                    audit(x, heft)
                    lanes = [(arm, budget) for budget in protocol["budgets_ms"] for arm in protocol["arms"]]
                    random.Random(seed + 71).shuffle(lanes)
                    for arm, budget in lanes:
                        if arm not in methods or budget not in budgets:
                            continue
                        result, wall, late, evaluated = native.search(x, initial, arm, budget, protocol["guard_ms"], seed)
                        value = audit(x, result, initial["order"] if arm == "Assign-Local" else None)
                        record = dict(graph=row["id"], pool=row["pool"], panel=args.panel, ccr=ccr,
                                      seed=seed, input_sha256=x["input_sha256"], start=name,
                                      start_makespan=initial["makespan_units"], heft=heft["makespan_units"],
                                      method=arm, budget_ms=budget, wall_ms=wall, hard_timeout=late,
                                      evaluated=evaluated, audited=True, makespan=value, schedule=result)
                        print(json.dumps(record), file=stream, flush=True)


if __name__ == "__main__":
    main()
