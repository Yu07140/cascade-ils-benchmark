package cascadeils;

import java.io.PrintStream;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Random;

public final class CascadeOperators {
    public record Move(Schedule schedule, String description) {}
    public record SearchResult(Schedule schedule, int improvements) {}

    private CascadeOperators() {}

    public static Move orderEFT(DagInstance g, Schedule cur) {
        return orderEFT(g, cur, SearchControl.manual(null));
    }

    static Move orderEFT(DagInstance g, Schedule cur, SearchControl control) {
        for (int i = 0; i < g.n; i++) {
            int earliest = earliestPosition(g, cur.order, i);
            for (int j = i - 1; j >= earliest; j--) {
                if (!control.canEvaluate()) return null;
                Schedule cand = Schedule.decode(g, moveEarlier(cur.order, i, j), null, 0);
                if (cand.mk < cur.mk)
                    return new Move(cand, "Order-EFT: move T" + cur.order[i] + " to index " + j);
            }
        }
        return null;
    }

    public static Move pin(DagInstance g, Schedule cur) {
        return pin(g, cur, SearchControl.manual(null));
    }

    private static Move pin(DagInstance g, Schedule cur, SearchControl control) {
        for (int i = 0; i < g.n; i++) {
            int v = cur.order[i];
            for (int p = 0; p < g.q; p++) {
                if (p == cur.assign[v]) continue;
                if (!control.canEvaluate()) return null;
                Schedule cand = pinAt(g, cur, i, p);
                if (cand.mk < cur.mk) return new Move(cand, pinDescription(cur, v, p));
            }
        }
        return null;
    }

    public static Move assignLocal(DagInstance g, Schedule cur) {
        return assignLocal(g, cur, SearchControl.manual(null));
    }

    private static Move assignLocal(DagInstance g, Schedule cur, SearchControl control) {
        // Keep every other assignment so this move measures a local change.
        for (int v : cur.order) {
            for (int p = 0; p < g.q; p++) {
                if (p == cur.assign[v]) continue;
                if (!control.canEvaluate()) return null;
                int[] fixed = cur.assign.clone();
                fixed[v] = p;
                Schedule cand = Schedule.decode(g, cur.order, fixed, g.n);
                if (cand.mk < cur.mk)
                    return new Move(cand, "Assign-Local: move T" + v + " from P" + cur.assign[v] + " to P" + p);
            }
        }
        if (!control.canEvaluate()) return null;
        for (DagInstance.Edge e : crossEdges(g, cur)) {
            for (int p = 0; p < g.q; p++) {
                if (!control.canEvaluate()) return null;
                Schedule cand = colocate(g, cur, e, p);
                if (cand.mk < cur.mk) return new Move(cand, "Assign-Local: " + edgeDescription(e, p));
            }
        }
        return null;
    }

    public static Schedule repair(DagInstance g, Schedule cur, PrintStream trace) {
        return repairCounted(g, cur, trace).schedule();
    }

    static SearchResult repairCounted(DagInstance g, Schedule cur, PrintStream trace) {
        return repairCounted(g, cur, SearchControl.manual(trace));
    }

    private static SearchResult repairCounted(DagInstance g, Schedule cur, SearchControl control) {
        // Exhaust each neighborhood by accepting the first strict improvement.
        int improvements = 0;
        Move move;
        while (control.canEvaluate() && (move = orderEFT(g, cur, control)) != null) {
            cur = accept(cur, move, control.trace());
            improvements++;
        }
        while (control.canEvaluate() && (move = pin(g, cur, control)) != null) {
            cur = accept(cur, move, control.trace());
            improvements++;
        }
        while (control.canEvaluate() && (move = assignLocal(g, cur, control)) != null) {
            cur = accept(cur, move, control.trace());
            improvements++;
        }
        return new SearchResult(cur, improvements);
    }

    static SearchResult iteratedSearch(DagInstance g, Schedule start, int iters, long seed, SearchControl control) {
        PrintStream trace = control.trace();
        if (trace != null) trace.println("\nInitial repair");
        SearchResult initial = repairCounted(g, start, control);
        Schedule best = initial.schedule();
        int improvements = initial.improvements();
        Random random = new Random(seed);
        for (int i = 0; i < iters && control.canEvaluate(); i++) {
            Move kick = kick(g, best, i, random);
            if (kick == null) continue;
            if (trace != null) trace.printf("%nILS %d: %s (trial makespan %d)%n",
                i + 1, kick.description(), kick.schedule().mk);
            Schedule trial = repairCounted(g, kick.schedule(), control).schedule();
            if (trial.mk < best.mk) {
                best = trial;
                improvements++;
                if (trace != null) {
                    trace.println("New global best");
                    trace.print(best.detailString());
                }
            }
        }
        return new SearchResult(best, improvements);
    }

    public static Move kick(DagInstance g, Schedule best, int iteration, Random random) {
        // Rotate the move type and allow a worse trial so repair can explore another schedule.
        switch (iteration % 3) {
            case 0:
                if (g.q == 1) return null;
                int i = random.nextInt(g.n), v = best.order[i];
                int p = random.nextInt(g.q - 1);
                if (p >= best.assign[v]) p++;
                return new Move(pinAt(g, best, i, p), pinDescription(best, v, p));
            case 1:
                List<Integer> movable = new ArrayList<>();
                for (int j = 1; j < g.n; j++) {
                    if (earliestPosition(g, best.order, j) < j) movable.add(j);
                }
                if (movable.isEmpty()) return null;
                int from = movable.get(random.nextInt(movable.size()));
                int first = earliestPosition(g, best.order, from);
                int to = first + random.nextInt(from - first);
                return new Move(Schedule.decode(g, moveEarlier(best.order, from, to), null, 0),
                    "Order-EFT: move T" + best.order[from] + " to index " + to);
            case 2:
                List<DagInstance.Edge> edges = crossEdges(g, best);
                if (edges.isEmpty()) return null;
                DagInstance.Edge edge = edges.get(random.nextInt(edges.size()));
                int target = random.nextInt(g.q);
                return new Move(colocate(g, best, edge, target), edgeDescription(edge, target));
            default:
                throw new IllegalArgumentException("Iteration must be nonnegative.");
        }
    }

    private static Schedule accept(Schedule cur, Move move, PrintStream trace) {
        if (trace != null) {
            trace.printf("  Accepted %s (%d -> %d)%n", move.description(), cur.mk, move.schedule().mk);
            trace.print(move.schedule().detailString());
        }
        return move.schedule();
    }

    private static int earliestPosition(DagInstance g, int[] order, int i) {
        // A task can move forward only as far as the slot after its last predecessor.
        int earliest = 0;
        for (int prev : g.preds[order[i]]) {
            for (int j = earliest; j < i; j++) {
                if (order[j] == prev) {
                    earliest = j + 1;
                    break;
                }
            }
        }
        return earliest;
    }

    private static int[] moveEarlier(int[] order, int from, int to) {
        int[] moved = order.clone();
        System.arraycopy(order, to, moved, to + 1, from - to);
        moved[to] = order[from];
        return moved;
    }

    private static Schedule pinAt(DagInstance g, Schedule cur, int i, int p) {
        int[] fixed = cur.assign.clone();
        fixed[cur.order[i]] = p;
        // The prefix replays on its assigned processors. EFT can reassign the suffix.
        return Schedule.decode(g, cur.order, fixed, i + 1);
    }

    private static Schedule colocate(DagInstance g, Schedule cur, DagInstance.Edge e, int p) {
        int[] fixed = cur.assign.clone();
        fixed[e.from()] = fixed[e.to()] = p;
        return Schedule.decode(g, cur.order, fixed, g.n);
    }

    private static List<DagInstance.Edge> crossEdges(DagInstance g, Schedule cur) {
        return g.edges.stream().filter(e -> cur.assign[e.from()] != cur.assign[e.to()])
            .sorted(Comparator.comparingInt(DagInstance.Edge::comm).reversed()
                .thenComparingInt(DagInstance.Edge::from).thenComparingInt(DagInstance.Edge::to))
            .toList();
    }

    private static String pinDescription(Schedule cur, int v, int p) {
        return "Pin: T" + v + " from P" + cur.assign[v] + " to P" + p + "; replay suffix with EFT";
    }

    private static String edgeDescription(DagInstance.Edge e, int p) {
        return "colocate T" + e.from() + " and T" + e.to() + " on P" + p;
    }
}
