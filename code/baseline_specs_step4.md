# Step 4 native multistart baselines

Append `#include "multistart.inc"` after the complete frozen `dag_core.cpp` in the Step 4 translation unit. The entry point uses the existing C linkage, native types, output layout, and statistics layout.

```cpp
DAG_EXPORT Index tournament_multistart(
    const Instance* graph, Index arm, std::uint64_t seed, Tick ns,
    const Index* start_order, const Index* start_machine, Output* winner,
    TournamentStats* stats, std::uint64_t* evolution_improvements) noexcept;
```

## Start and timing contract

- Each call receives one externally constructed start, S0. Both input arrays have `graph->n` entries. `start_order` is a topological permutation and `start_machine` is indexed by task ID. S0 is the native fixed-assignment insertion replay of these arrays. The caller supplies starts that reproduce their original makespan under this replay.
- The global incumbent begins at S0. Strict improvements replace it, so equal makespans preserve S0 when it is still the incumbent. The caller supplies four writable arrays of length `graph->n` in `winner` and a writable `stats`. The evolution counter is optional for native callers that do not collect it. Invalid input or internal failure uses the existing status codes.
- The soft deadline starts at native entry. Mandatory S0 replay counts in `init_ns` and can finish past the soft deadline to provide a fallback. An exhausted or nonpositive budget returns the reconstructed start without search. The existing one-shot constructors also run to completion once started. `wall_ns` includes output copying. The caller owns the hard wall-clock limit and its S0 fallback.
- Arm 7 creates a separate full EFT replay of `order0` and descends from that plan with the existing `order_search`, even when the replay has a worse makespan than S0. This keeps every cached prefix in the pure order arm EFT-derived. The return value is the best of S0, the EFT replay and its descent. If the EFT replay reaches the deadline, the return value is S0. Arms 18 and 19 use the same EFT replay as their first population member and maintain S0 separately as the global incumbent.
- For arms 18 and 19, `evaluated` uses the shared completed/pruned evaluation count, including the initial EFT decode. `accepted` counts strict global improvements from all sources. `iterations` counts complete generations. A completed offspring evaluation that improves the global best within the soft deadline counts even if its generation is interrupted.
- `evolution_improvements` is zero for arms 0–17. For arm 18 it counts strict global improvements at evaluation of the two crossover offspring, including offspring that underwent mutation. For arm 19 it counts strict global improvements at evaluation of biased-crossover offspring, before local search. Seed decoding, random initialization, BRKGA mutants, local search and restart sampling contribute zero to this counter. The smoke gate is applied per arm and budget across the sample.

## Arm IDs

| ID | Native call or behavior |
| ---: | --- |
| 0 | S0 pass-through |
| 1 | `construct_mpeft` |
| 2 | `ils_search` |
| 3 | `vns_search` |
| 4 | `lns_search` |
| 5 | `mpqga_search` |
| 6 | `rrega_search` |
| 7 | `order_search` from the separate EFT working seed |
| 8 | `local_search(..., true)` |
| 9 | `pin_search` |
| 10 | `order_search` for the first half of remaining time, then `local_search(..., true)` until the deadline |
| 11 | `construct_predictive(..., false)` (PEFT, scalar communication) |
| 12 | `construct_predictive(..., true)` (IPPTS, scalar communication) |
| 13 | `vns_v623` |
| 14 | `lns_v623` |
| 15 | `mpqga_v623` |
| 16 | `cascade_ils_v623(..., false)` (OrderLocalILS) |
| 17 | `cascade_ils_v623(..., true)` (CascadeILS) |
| 18 | HGA-Ph2 |
| 19 | BRKGA-EFT-LS |

The legacy search calls other than arm 7 receive S0 directly and use their original search internals and statistics. Arm 7 records a strict EFT seed improvement in `accepted` when applicable and then uses the original descent counters.

## Population budget

Both new arms size the population once after the first EFT evaluation. The sizing heuristic divides remaining wall time by four times the measured EFT evaluation time, clamps to the range of 2–40 for HGA or 4–40 for BRKGA, then rounds down to an even integer. This targets roughly one quarter of the remaining budget for initialization at the measured evaluation rate. Individual evaluations are still deadline-limited. If the initial population is interrupted, the arm returns the best completed schedule. Single-task instances use the better of S0 and the seed replay and skip population search.

## 18 · HGA-Ph2

Barredo and Puente (2023), Sections 3.2, 3.3 and 4.2 and Algorithm 1, specify an order-only EFT hybrid with random mating, CrossoverOrder, precedence-preserving relocation, Lamarckian recoding, and 4-to-2 parent–offspring replacement. The paper uses crossover probability 1.0, mutation probability 0.1, population 100 and 1,000 generations. Step 4 uses the shared benchmark insertion EFT and communication model, one external-start EFT seed in the spirit of the paper's seeded variant, the smaller even population above, and the earlier of the soft deadline and 1,000 generations. [Barredo and Puente (2023)](https://link.springer.com/article/10.1007/s11047-023-09950-5)

- Initialize the remaining chromosomes by repeatedly drawing uniformly from the precedence-ready set. Shuffle the entire population each generation and pair adjacent members.
- Draw one internal cut per pair. Create two children by taking a prefix from one parent followed by the missing tasks in the other parent's order. Independently mutate each child with probability 0.1 by relocating a uniformly selected task within its legal insertion range. Immediate parents and children suffice to bound that range on a topological permutation.
- Evaluate each chromosome by full insertion EFT. Recode its genes in ascending scheduled start time, then task ID. Positive execution times and nonnegative transfer costs guarantee that this is a topological order. The recoded genes are used for mating and the just-evaluated phenotype supplies fitness. The stored result keeps the actual decoded order, mapping and timestamps so it can be replayed exactly.
- Each family contributes its two best members to the next generation. Equal fitness retains the original family order, with the parents listed first.

## 19 · BRKGA-EFT-LS

- Each task has one key in `[0,1)`. A ready-task priority queue chooses the highest key, with task ID breaking ties. The resulting topological order is evaluated by full insertion EFT. The seed is encoded as evenly spaced descending keys in task order.
- Copy the best 20% into the next generation. Generate 15% as independent uniform-key mutants. Fill the remainder with offspring from a uniformly selected elite and a uniformly selected non-elite. Independently take the elite key with probability 0.70 at each locus. Elite and mutant counts are rounded to the nearest integer, with at least one of each. Stable makespan ranking keeps insertion order on ties.
- If a completed generation yields a new global best, refine that schedule with the shared fixed-order Assign-Local, including blocking exchanges, for at most one tenth of remaining search time. Preserve the refined assignment in the returned incumbent. The population keeps the chromosome and its canonical EFT fitness because the keys encode task priority alone.
- After eight complete generations without strict improvement in the population best, retain its leading member and refill with fresh uniform-key members. The global incumbent, including S0 if it still leads, survives every restart. Search generations stop at the soft deadline.
