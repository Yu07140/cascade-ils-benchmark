"""Topology conversion from the frozen benchmark catalog builder."""
from collections import Counter
from heapq import heapify, heappop, heappush
import json


def index_dag(n, edges):
    pred, succ = [[] for _ in range(n)], [[] for _ in range(n)]
    for u, v in sorted(edges):
        if not (0 <= u < n and 0 <= v < n and u != v):
            raise ValueError("invalid endpoint")
        pred[v].append(u)
        succ[u].append(v)
    degree = list(map(len, pred))
    ready = [v for v, count in enumerate(degree) if count == 0]
    heapify(ready)
    order = []
    depth = [1] * n
    while ready:
        u = heappop(ready)
        order.append(u)
        for v in succ[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            degree[v] -= 1
            if degree[v] == 0:
                heappush(ready, v)
    if len(order) != n or not order:
        raise ValueError("empty or cyclic workflow")
    return pred, succ, order, depth


def normalize(n, edges, with_virtual):
    pred, succ, order, depth = index_dag(n, edges)
    width = max(Counter(depth).values())
    features = dict(tasks=n, source_edges=len(edges), longest_chain=max(depth),
                    max_layer_width=width, parallelism_ratio=n/max(depth),
                    max_layer_fraction=width/n)
    idx = {old: new for new, old in enumerate(order)}
    ordered = {(idx[u], idx[v]) for u, v in edges}
    virtual = []
    if with_virtual:
        if sum(not group for group in pred) > 1:
            ordered = {(u+1, v+1) for u, v in ordered}
            ordered.update((0, idx[v]+1) for v, group in enumerate(pred) if not group)
            virtual.append(0)
        if sum(not group for group in succ) > 1:
            shift = len(virtual)
            ordered.update((idx[u]+shift, n+shift) for u, group in enumerate(succ) if not group)
            virtual.append(n+shift)
    total = n + len(virtual)
    pred, succ, order, _ = index_dag(total, ordered)
    if sum(not x for x in pred) != 1 or sum(not x for x in succ) != 1:
        raise ValueError("expected one source and one sink")
    if order != list(range(total)) or not all(u < v for u, v in ordered):
        raise ValueError("internal indexing must be topological")
    return dict(n=total, edges=sorted(ordered), virtual=virtual), features


def parse(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    workflow = data.get("workflow")
    if not isinstance(workflow, dict):
        raise ValueError("missing workflow")
    spec = workflow.get("specification", workflow)
    tasks = spec["tasks"]
    names = [row.get("id", row.get("name")) for row in tasks]
    idx = {name: i for i, name in enumerate(names)}
    if len(idx) != len(names) or None in idx:
        raise ValueError("duplicate or missing task id")
    edges = {(idx[parent], v) for v, row in enumerate(tasks) for parent in row.get("parents", [])}
    edges.update((u, idx[child]) for u, row in enumerate(tasks) for child in row.get("children", []))
    observations = workflow.get("execution", {}).get("tasks", tasks)
    runtime = sum(isinstance(t.get("runtimeInSeconds", t.get("runtime")), (int, float))
                  and t.get("runtimeInSeconds", t.get("runtime")) > 0 for t in observations)
    files = spec.get("files", [])
    file_sizes = sum(isinstance(f.get("sizeInBytes", f.get("size")), (int, float))
                     for f in files if isinstance(f, dict))
    return len(names), edges, dict(runtime_records=runtime, file_size_records=file_sizes,
                                   schema=data.get("schemaVersion"))
