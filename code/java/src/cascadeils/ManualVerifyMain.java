package cascadeils;

import java.nio.file.Path;

public final class ManualVerifyMain {
    public static void main(String[] args) throws Exception {
        Path input = Path.of(args.length == 0 ? "data/diamond6.json" : args[0]);
        DagInstance dag = DagInstance.loadJson(input);
        Schedule start = InitialHeuristics.heft(dag);
        System.out.println("HEFT start");
        System.out.print(start.detailString());

        Schedule best = traceIls(dag, start, 10, 42L).schedule();
        System.out.println("\nFinal makespan: " + best.mk);
    }

    static CascadeOperators.SearchResult traceIls(DagInstance dag, Schedule start, int iters, long seed) {
        return CascadeOperators.iteratedSearch(dag, start, iters, seed, SearchControl.manual(System.out));
    }
}
