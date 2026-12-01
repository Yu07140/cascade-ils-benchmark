package cascadeils;

import java.io.PrintStream;
import java.util.concurrent.TimeUnit;

record SearchControl(boolean timed, long deadline, PrintStream trace) {
    static SearchControl manual(PrintStream trace) {
        return new SearchControl(false, 0, trace);
    }

    static SearchControl deadline(long start, int budgetMs) {
        return new SearchControl(true, start + TimeUnit.MILLISECONDS.toNanos(budgetMs), null);
    }

    boolean canEvaluate() {
        return !timed || System.nanoTime() - deadline < 0;
    }
}
