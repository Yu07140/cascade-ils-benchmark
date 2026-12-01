package cascadeils;

import java.util.Arrays;
import java.util.BitSet;

public final class InitialHeuristics {
    private InitialHeuristics() {}

    public static Schedule heft(DagInstance g) {
        int[] topo = g.topologicalOrder(null);
        double[] rank = new double[g.n];
        for (int i = g.n - 1; i >= 0; i--) {
            int u = topo[i];
            double tail = 0;
            for (int v : g.succs[u]) tail = Math.max(tail, g.transfer(u, v) + rank[v]);
            rank[u] = Arrays.stream(g.w[u]).average().orElseThrow() + tail;
        }
        return Schedule.decode(g, g.topologicalOrder(rank), null, 0);
    }

    public static Schedule peft(DagInstance g) {
        return predictive(g, false);
    }

    public static Schedule ippts(DagInstance g) {
        return predictive(g, true);
    }

    private static Schedule predictive(DagInstance g, boolean ippts) {
        int[] topo = g.topologicalOrder(null);
        double[][] cost = new double[g.n][g.q], penalty = new double[g.n][g.q];
        double[] rank = new double[g.n];
        for (int i = g.n - 1; i >= 0; i--) {
            int u = topo[i];
            // OCT is zero at a sink. PCM includes the sink's own execution time.
            if (ippts && g.succs[u].length == 0) {
                for (int p = 0; p < g.q; p++) cost[u][p] = g.w[u][p];
            }
            for (int v : g.succs[u]) {
                double[] row = new double[g.q];
                for (int p = 0; p < g.q; p++)
                    row[p] = cost[v][p] + g.w[v][p] + (ippts ? g.w[u][p] : 0);
                double remote = Arrays.stream(row).min().orElseThrow() + g.transfer(u, v);
                for (int p = 0; p < g.q; p++)
                    cost[u][p] = Math.max(cost[u][p], Math.min(row[p], remote));
            }
            rank[u] = Math.rint(Arrays.stream(cost[u]).average().orElseThrow() * 1e6) * 1e-6;
            if (ippts) rank[u] *= g.succs[u].length;
            // EFT already includes the current task's execution time.
            for (int p = 0; p < g.q; p++) penalty[u][p] = cost[u][p] - (ippts ? g.w[u][p] : 0);
        }
        return Schedule.decode(g, g.topologicalOrder(rank), null, 0, penalty, 1e-12);
    }

    public static Schedule mpeft(DagInstance g) {
        int[] topo = g.topologicalOrder(null);
        BitSet[] descendants = new BitSet[g.n];
        double[] direct = new double[g.n], rank = new double[g.n];
        double[][] oct = new double[g.n][g.q], penalty = new double[g.n][g.q];
        for (int i = g.n - 1; i >= 0; i--) {
            int u = topo[i];
            int[] children = g.succs[u];
            descendants[u] = new BitSet(g.n);
            double outgoing = 0, sumRank = 0;
            for (int v : children) {
                descendants[u].set(v);
                descendants[u].or(descendants[v]);
                outgoing += g.transfer(u, v);
                sumRank += rank[v];
            }
            // Count descendants once even when several paths lead to the same task.
            direct[u] = Arrays.stream(g.w[u]).min().orElseThrow() + outgoing;
            rank[u] = direct[u];
            for (int v = descendants[u].nextSetBit(0); v >= 0; v = descendants[u].nextSetBit(v + 1))
                rank[u] += direct[v];
            for (int p = 0; p < g.q; p++) {
                int critical = -1;
                for (int v : children) {
                    double next = oct[v][p] + g.w[v][p];
                    for (int r = 0; r < g.q; r++)
                        next = Math.min(next, oct[v][r] + g.w[v][r] + g.transfer(u, v));
                    if (next > oct[u][p] || (next == oct[u][p] && (critical < 0 || v < critical))) {
                        oct[u][p] = next;
                        critical = v;
                    }
                }
                double denominator = sumRank + outgoing;
                double weight = children.length > g.q + 1 && denominator > 0 ? rank[critical] / denominator : 1;
                penalty[u][p] = oct[u][p] * weight;
            }
        }
        return Schedule.decode(g, g.topologicalOrder(rank), null, 0, penalty, 0);
    }
}
