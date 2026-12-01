package cascadeils;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

public final class DagInstance {
    public record Edge(int from, int to, int comm) {}

    public final int n, q;
    public final int[][] w, comm, preds, succs;
    public final List<Edge> edges;

    DagInstance(int[][] w, List<Edge> edges) {
        this.w = w;
        this.edges = List.copyOf(edges);
        n = w.length;
        q = w[0].length;
        comm = new int[n][n];
        List<List<Integer>> incoming = new ArrayList<>();
        List<List<Integer>> outgoing = new ArrayList<>();
        for (int v = 0; v < n; v++) {
            incoming.add(new ArrayList<>());
            outgoing.add(new ArrayList<>());
        }
        for (Edge e : edges) {
            if (e.from < 0 || e.from >= n || e.to < 0 || e.to >= n)
                throw new IllegalArgumentException("Edge endpoint outside 0 through " + (n - 1));
            if (outgoing.get(e.from).contains(e.to))
                throw new IllegalArgumentException("Duplicate edge T" + e.from + " -> T" + e.to);
            comm[e.from][e.to] = e.comm;
            incoming.get(e.to).add(e.from);
            outgoing.get(e.from).add(e.to);
        }
        preds = rows(incoming);
        succs = rows(outgoing);
        topologicalOrder(null); // Reject cycles before any search starts.
    }

    private static int[][] rows(List<List<Integer>> lists) {
        return lists.stream().map(row -> row.stream().mapToInt(Integer::intValue).toArray())
            .toArray(int[][]::new);
    }

    int[] topologicalOrder(double[] rank) {
        int[] pending = new int[n], order = new int[n];
        // Rank only ready tasks so every decoder sees all predecessors first.
        PriorityQueue<Integer> ready = new PriorityQueue<>((a, b) -> {
            int byRank = rank == null ? 0 : Double.compare(rank[b], rank[a]);
            return byRank != 0 ? byRank : Integer.compare(a, b);
        });
        for (int v = 0; v < n; v++) {
            pending[v] = preds[v].length;
            if (pending[v] == 0) ready.add(v);
        }
        for (int i = 0; i < n; i++) {
            if (ready.isEmpty()) throw new IllegalArgumentException("The DAG contains a directed cycle.");
            int v = order[i] = ready.remove();
            for (int u : succs[v]) if (--pending[u] == 0) ready.add(u);
        }
        return order;
    }

    int transfer(int u, int v) {
        return q == 1 ? 0 : comm[u][v];
    }

    public static DagInstance loadJson(Path path) throws IOException {
        Map<?, ?> root = object(new InstanceJson(Files.readString(path)).read());
        int n = nonnegative(root.get("n"), "n"), q = nonnegative(root.get("q"), "q");
        if (n == 0 || q == 0) throw new IllegalArgumentException("n and q must be positive.");
        List<?> matrix = array(root.get("w"), "w");
        if (matrix.size() != n) throw new IllegalArgumentException("w must have n rows.");
        int[][] w = new int[n][];
        for (int v = 0; v < n; v++) {
            List<?> row = array(matrix.get(v), "w[" + v + "]");
            if (row.size() != q) throw new IllegalArgumentException("Each w row must have q entries.");
            w[v] = new int[q];
            for (int p = 0; p < q; p++) w[v][p] = nonnegative(row.get(p), "execution time");
        }
        List<Edge> edges = new ArrayList<>();
        for (Object entry : array(root.get("edges"), "edges")) {
            Map<?, ?> edge = object(entry);
            edges.add(new Edge(nonnegative(edge.get("from"), "from"),
                nonnegative(edge.get("to"), "to"), nonnegative(edge.get("comm"), "comm")));
        }
        return new DagInstance(w, edges);
    }

    private static Map<?, ?> object(Object value) {
        if (value instanceof Map<?, ?> map) return map;
        throw new IllegalArgumentException("Expected a JSON object.");
    }

    private static List<?> array(Object value, String name) {
        if (value instanceof List<?> list) return list;
        throw new IllegalArgumentException(name + " must be an array.");
    }

    private static int nonnegative(Object value, String name) {
        if (value instanceof Integer number && number >= 0) return number;
        throw new IllegalArgumentException(name + " must be a nonnegative integer.");
    }

    // This reader handles the objects, arrays, keys, and integers used by the input schema.
    private static final class InstanceJson {
        private final String text;
        private int pos;

        InstanceJson(String text) {
            this.text = text.startsWith("\uFEFF") ? text.substring(1) : text;
        }

        Object read() {
            Object result = value();
            space();
            if (pos != text.length()) throw error("Unexpected text after the root value");
            return result;
        }

        private Object value() {
            if (take('{')) return readObject();
            if (take('[')) return readArray();
            space();
            int start = pos;
            if (pos < text.length() && text.charAt(pos) == '-') pos++;
            if (pos >= text.length() || !digit(text.charAt(pos))) throw error("Expected an integer");
            if (text.charAt(pos++) != '0')
                while (pos < text.length() && digit(text.charAt(pos))) pos++;
            try {
                return Integer.parseInt(text.substring(start, pos));
            } catch (NumberFormatException ex) {
                throw error("Integer outside the 32-bit range");
            }
        }

        private Map<String, Object> readObject() {
            Map<String, Object> result = new LinkedHashMap<>();
            if (take('}')) return result;
            do {
                require('"');
                int start = pos;
                while (pos < text.length() && text.charAt(pos) != '"') {
                    char c = text.charAt(pos++);
                    if (c == '\\' || c < 32) throw error("Use plain JSON field names");
                }
                if (pos == text.length()) throw error("Unclosed field name");
                String key = text.substring(start, pos++);
                require(':');
                if (result.putIfAbsent(key, value()) != null) throw error("Duplicate field " + key);
            } while (take(','));
            require('}');
            return result;
        }

        private List<Object> readArray() {
            List<Object> result = new ArrayList<>();
            if (take(']')) return result;
            do { result.add(value()); } while (take(','));
            require(']');
            return result;
        }

        private static boolean digit(char c) {
            return c >= '0' && c <= '9';
        }

        private void space() {
            while (pos < text.length() && " \t\r\n".indexOf(text.charAt(pos)) >= 0) pos++;
        }

        private boolean take(char c) {
            space();
            if (pos == text.length() || text.charAt(pos) != c) return false;
            pos++;
            return true;
        }

        private void require(char c) {
            if (!take(c)) throw error("Expected '" + c + "'");
        }

        private IllegalArgumentException error(String message) {
            return new IllegalArgumentException(message + " at character " + (pos + 1));
        }
    }
}
