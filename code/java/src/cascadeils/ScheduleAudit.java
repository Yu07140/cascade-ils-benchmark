package cascadeils;

import java.util.ArrayList;
import java.util.List;
import java.util.NavigableMap;
import java.util.TreeMap;

final class ScheduleAudit {
    private ScheduleAudit() {}

    static void verify(DagInstance g, Schedule s) {
        if (s.order.length != g.n || s.assign.length != g.n || s.st.length != g.n || s.fn.length != g.n)
            throw new IllegalStateException("Wrong schedule dimensions.");
        boolean[] seen = new boolean[g.n];
        long[] completion = new long[g.n];
        List<NavigableMap<Long, Long>> calendars = new ArrayList<>();
        for (int p = 0; p < g.q; p++) calendars.add(new TreeMap<>());
        long makespan = 0;
        for (int v : s.order) {
            if (v < 0 || v >= g.n || seen[v]) throw new IllegalStateException("Order is not a permutation.");
            int p = s.assign[v];
            if (p < 0 || p >= g.q) throw new IllegalStateException("Invalid processor for T" + v);
            long release = 0;
            for (int u : g.preds[v]) {
                if (!seen[u]) throw new IllegalStateException("Predecessor is absent before T" + v);
                long lag = s.assign[u] == p ? 0 : g.comm[u][v];
                release = Math.max(release, completion[u] + lag);
            }
            if (s.st[v] < release) throw new IllegalStateException("Dependency or transfer violated at T" + v);
            int duration = g.w[v][p];
            NavigableMap<Long, Long> slots = calendars.get(p);
            long replayStart = release;
            if (duration > 0) {
                var previous = slots.floorEntry(s.st[v]);
                var next = slots.ceilingEntry(s.st[v]);
                if ((previous != null && previous.getValue() > s.st[v]) ||
                    (next != null && next.getKey() < s.fn[v]))
                    throw new IllegalStateException("Processor overlap at T" + v);

                // Replay the earliest free interval on the prescribed processor.
                for (var slot : slots.entrySet()) {
                    if (slot.getValue() <= replayStart) continue;
                    if (slot.getKey() - replayStart >= duration) break;
                    replayStart = slot.getValue();
                }
            }
            long end = replayStart + duration;
            if (s.st[v] != replayStart || s.fn[v] != end)
                throw new IllegalStateException("Independent replay differs at T" + v);
            if (duration > 0) slots.put(replayStart, end);
            completion[v] = end;
            seen[v] = true;
            makespan = Math.max(makespan, end);
        }
        if (makespan != s.mk) throw new IllegalStateException("Reported makespan differs from replay.");
    }
}
