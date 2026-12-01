"""Verify a returned schedule with an independent Python insertion replay."""
from bisect import insort


def audit(instance, schedule, fixed_order=None):
    n, q = instance["n"], instance["q"]
    order, assignment = schedule["order"], schedule["assignment"]
    if sorted(order) != list(range(n)) or len(assignment) != n:
        raise ValueError("Schedule must contain every task exactly once")
    if fixed_order is not None and order != fixed_order:
        raise ValueError("Fixed-order search changed the construction order")
    if any(not 0 <= p < q for p in assignment):
        raise ValueError("Invalid processor")
    parents = [[] for _ in range(n)]
    for (u, v), cost in zip(instance["edges"], instance["c"], strict=True):
        parents[v].append((u, cost))

    calendars = [[] for _ in range(q)]
    starts, finishes = [None] * n, [None] * n
    for v in order:
        p = assignment[v]
        ready = 0
        for u, cost in parents[v]:
            if finishes[u] is None:
                raise ValueError(f"Order violates dependency {u} -> {v}")
            ready = max(ready, finishes[u] + cost[assignment[u]][p])
        work = instance["w"][v][p]
        start = ready
        for left, right in calendars[p]:
            if start + work <= left:
                break
            start = max(start, right)
        end = start + work
        insort(calendars[p], (start, end))
        starts[v], finishes[v] = start, end

    makespan = max(finishes)
    if (starts, finishes, makespan) != (schedule["starts"], schedule["finishes"], schedule["makespan_units"]):
        raise ValueError("Recorded schedule differs from independent insertion replay")
    return makespan
