package cascadeils;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public final class Schedule {
    public final int[] order, assign;
    public final long[] st, fn;
    public final long mk;

    private Schedule(int[] order, int[] assign, long[] st, long[] fn, long mk) {
        this.order = order.clone();
        this.assign = assign;
        this.st = st;
        this.fn = fn;
        this.mk = mk;
    }

    public static Schedule decode(DagInstance g, int[] order, int[] fixedAssign, int lockPrefix) {
        return decode(g, order, fixedAssign, lockPrefix, null, 0);
    }

    static Schedule decode(DagInstance g, int[] order, int[] fixedAssign, int lockPrefix,
                           double[][] penalty, double tolerance) {
        if (order.length != g.n || lockPrefix < 0 || lockPrefix > g.n ||
            (lockPrefix > 0 && (fixedAssign == null || fixedAssign.length != g.n)))
            throw new IllegalArgumentException("Invalid order or fixed prefix.");

        int[] assign = new int[g.n];
        Arrays.fill(assign, -1);
        long[] st = new long[g.n], fn = new long[g.n];
        List<List<Integer>> calendars = new ArrayList<>();
        for (int p = 0; p < g.q; p++) calendars.add(new ArrayList<>());
        long mk = 0;

        for (int i = 0; i < g.n; i++) {
            int v = order[i];
            if (v < 0 || v >= g.n || assign[v] >= 0)
                throw new IllegalArgumentException("Order must list each task once.");
            for (int u : g.preds[v]) if (assign[u] < 0)
                throw new IllegalArgumentException("Order violates edge T" + u + " -> T" + v);

            // A value of -1 releases this task for EFT, even inside a fixed prefix.
            int fixed = i < lockPrefix ? fixedAssign[v] : -1;
            if (fixed < -1 || fixed >= g.q) throw new IllegalArgumentException("Invalid processor.");
            int first = fixed == -1 ? 0 : fixed;
            int limit = fixed == -1 ? g.q : fixed + 1;
            long[] start = new long[g.q], finish = new long[g.q];
            double[] score = new double[g.q];
            double minScore = Double.POSITIVE_INFINITY;
            for (int p = first; p < limit; p++) {
                long ready = 0;
                for (int u : g.preds[v]) {
                    int lag = assign[u] == p ? 0 : g.comm[u][v];
                    ready = Math.max(ready, fn[u] + lag);
                }
                start[p] = firstSlot(calendars.get(p), st, fn, ready, g.w[v][p]);
                finish[p] = start[p] + g.w[v][p];
                score[p] = finish[p] + (penalty == null ? 0 : penalty[v][p]);
                minScore = Math.min(minScore, score[p]);
            }

            // Equal scores prefer the earlier finish and then the lower processor ID.
            double cap = minScore + tolerance * Math.max(1, Math.abs(minScore));
            int best = -1;
            for (int p = first; p < limit; p++) {
                if (score[p] <= cap && (best < 0 || finish[p] < finish[best])) best = p;
            }
            assign[v] = best;
            st[v] = start[best];
            fn[v] = finish[best];
            mk = Math.max(mk, fn[v]);
            if (fn[v] > st[v]) {
                List<Integer> calendar = calendars.get(best);
                int at = 0;
                while (at < calendar.size() && st[calendar.get(at)] < st[v]) at++;
                calendar.add(at, v);
            }
        }
        return new Schedule(order, assign, st, fn, mk);
    }

    private static long firstSlot(List<Integer> calendar, long[] st, long[] fn, long ready, int duration) {
        if (duration == 0) return ready;
        for (int u : calendar) {
            if (ready + duration <= st[u]) break;
            ready = Math.max(ready, fn[u]);
        }
        return ready;
    }

    public String detailString() {
        StringBuilder s = new StringBuilder();
        s.append("Makespan: ").append(mk).append("\nOrder: ").append(Arrays.toString(order))
            .append("\nAssign by task ID: ").append(Arrays.toString(assign)).append('\n');
        for (int v : order) {
            s.append("  T").append(v).append(" on P").append(assign[v])
                .append(" [").append(st[v]).append(", ").append(fn[v]).append("]\n");
        }
        return s.toString();
    }
}
