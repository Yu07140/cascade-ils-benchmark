// Included inside dag_core.cpp's anonymous namespace.

void ga_keep_improvement(SearchRun& run, Plan& incumbent, const Plan& candidate) {
    if (candidate.value < incumbent.value) {
        incumbent = candidate;
        ++run.accepted;
    }
}

std::vector<Index> ga_indegrees(const Instance& g) {
    std::vector<Index> degree(g.n);
    for (Index u = 0; u < g.n; ++u) {
        degree[u] = static_cast<Index>(g.incoming[u].size());
    }
    return degree;
}

bool rrega_encode_seed(SearchRun& run, const Plan& seed, std::vector<double>& genes) {
    const Instance& g = run.g;
    auto degree = ga_indegrees(g);
    ReadySet ready(g.n);
    for (Index u = 0; u < g.n; ++u) {
        if (degree[u] == 0) ready.add(u, 1);
    }

    for (Index i = 0; i < g.n; ++i) {
        if (run.expired()) return false;
        const Index task = seed.order[i];
        Index lo = 0, hi = ready.count;
        while (lo < hi) {
            const Index mid = lo + (hi - lo) / 2;
            if (ready.at(mid) < task) lo = mid + 1;
            else hi = mid;
        }
        if (lo == ready.count || ready.at(lo) != task) return false;
        genes[i] = (lo + 0.5) / ready.count;
        genes[static_cast<std::size_t>(g.n) + i] = (seed.machine[task] + 0.5) / g.q;
        ready.add(task, -1);
        for (Index child : g.outgoing[task]) {
            if (--degree[child] == 0) ready.add(child, 1);
        }
    }
    return true;
}

enum RregaRowKind : Index { rrega_seed, rrega_random, rrega_elite, rrega_child };

struct RregaDiagnosticRow {
    std::uint64_t generation;
    Tick makespan;
    Index kind, slot, p1, p2, task_gene, processor_gene, machine_mismatch, sample_slot;
};

struct RregaDiagnosticStats {
    std::uint64_t evaluated, accepted, iterations;
    Tick heft_value, best_value, wall_ns, eval_ns;
    Index rows_written, samples_written;
};

struct RregaTrace {
    const Plan& heft;
    RregaDiagnosticRow* rows;
    Index row_cap;
    Index* samples;
    Index sample_stride;
    Index rows_written = 0, samples_written = 0;
    std::uint64_t children_seen = 0;

    void record(RregaDiagnosticRow row, const Plan& plan) {
        if (rows_written == row_cap) return;
        row.makespan = plan.value;
        row.machine_mismatch = 0;
        for (std::size_t u = 0; u < plan.machine.size(); ++u) {
            row.machine_mismatch += plan.machine[u] != heft.machine[u];
        }
        row.sample_slot = -1;
        if (row.kind == rrega_child && sample_stride > 0 &&
            children_seen++ % sample_stride == 0) {
            row.sample_slot = samples_written++;
            auto* out = samples + 2 * static_cast<std::size_t>(row.sample_slot) * plan.order.size();
            std::copy(plan.order.begin(), plan.order.end(), out);
            std::copy(plan.machine.begin(), plan.machine.end(), out + plan.order.size());
        }
        rows[rows_written++] = row;
    }
};

template<bool trace_enabled = false>
void rrega_search_with_population(SearchRun& run, Plan& incumbent, Index pop_size, Index elites,
                                  RregaTrace* trace = nullptr) {
    const Index n = run.g.n;
    if (n < 1 || run.g.q < 1 || elites < 1 || elites >= pop_size ||
        (pop_size - elites) % 2 != 0) {
        throw std::invalid_argument("invalid RREGA population or DAG size");
    }
    if (run.expired()) return;
    const auto half = static_cast<std::size_t>(n);
    struct Individual {
        std::vector<double> genes;
        Tick value = 0;
    };
    std::vector<Individual> population, next;
    population.reserve(pop_size);
    next.reserve(pop_size);
    Plan trial(n);
    auto score = [&](Individual& individual) {
        if (run.chromosome(trial, individual.genes, run.end) != ok) return false;
        individual.value = trial.value;
        ga_keep_improvement(run, incumbent, trial);
        return true;
    };

    population.push_back({std::vector<double>(2 * half)});
    if (!rrega_encode_seed(run, incumbent, population[0].genes) || !score(population[0])) return;
    if constexpr (trace_enabled) trace->record({0, 0, rrega_seed, 0, -1, -1, -1, -1, 0, -1}, trial);
    for (Index slot = 1; slot < pop_size; ++slot) {
        if (run.expired()) return;
        population.push_back({std::vector<double>(2 * half)});
        for (double& gene : population.back().genes) gene = run.random();
        if (!score(population.back())) return;
        if constexpr (trace_enabled) {
            trace->record({0, 0, rrega_random, slot, -1, -1, -1, -1, 0, -1}, trial);
        }
    }

    std::vector<Index> rank(pop_size);
    while (!run.expired()) {
        for (Index slot = 0; slot < pop_size; ++slot) rank[slot] = slot;
        std::sort(rank.begin(), rank.end(), [&](Index a, Index b) {
            if (population[a].value != population[b].value) {
                return population[a].value < population[b].value;
            }
            return a < b;
        });
        next.clear();
        for (Index i = 0; i < elites; ++i) {
            if (run.expired()) return;
            next.push_back(population[rank[i]]);
            if (!score(next.back())) return;
            if constexpr (trace_enabled) {
                trace->record({run.iterations + 1, 0, rrega_elite, i, -1, -1, -1, -1, 0, -1}, trial);
            }
        }
        for (Index i = 0; i < pop_size - elites; i += 2) {
            if (run.expired()) return;
            const auto& a = population[rank[i]].genes;
            const auto& b = population[rank[i + 1]].genes;
            const auto left = run.uniform(0, n - 1);
            const auto right = half + run.uniform(0, n - 1);
            for (Index child = 0; child < 2; ++child) {
                if (run.expired()) return;
                const auto& parent = child == 0 ? a : b;
                const auto& donor = child == 0 ? b : a;
                next.push_back({parent});
                auto& genes = next.back().genes;
                std::copy(donor.begin() + left, donor.begin() + right, genes.begin() + left);
                const auto task_gene = run.uniform(0, n - 1);
                const auto processor_gene = half + run.uniform(0, n - 1);
                genes[task_gene] = run.random();
                genes[processor_gene] = run.random();
                if (!score(next.back())) return;
                if constexpr (trace_enabled) {
                    trace->record({run.iterations + 1, 0, rrega_child, elites + i + child,
                                   left, static_cast<Index>(right), task_gene,
                                   static_cast<Index>(processor_gene), 0, -1}, trial);
                }
            }
        }
        population.swap(next);
        ++run.iterations;
    }
}

constexpr Index rrega_population_size = 40;
constexpr Index rrega_elites = 4;

void rrega_search(SearchRun& run, Plan& incumbent) {
    rrega_search_with_population(run, incumbent, rrega_population_size, rrega_elites);
}

// Each sampled child uses 2*n contiguous Index values: order, then machine by task.
// Allocate ceil(row_cap / sample_stride) sample slots, or pass stride zero to disable sampling.
// The retained rows form a prefix; evaluated - rows_written is the exact dropped count.
DAG_EXPORT Index rrega_diagnostic(const Instance* graph, std::uint64_t seed, Tick ns,
                                  RregaDiagnosticRow* rows, Index row_cap, Index* samples,
                                  Index sample_stride, RregaDiagnosticStats* stats) noexcept {
    return guarded([&]() -> Index {
        const auto begin = Clock::now();
        if (!graph || !stats || ns < 0 || ns > time_left(begin, Clock::time_point::max()) ||
            row_cap < 0 || (row_cap > 0 && !rows) || sample_stride < 0 ||
            (row_cap > 0 && sample_stride > 0 && !samples)) return invalid;
        const auto stop = begin + std::chrono::nanoseconds(ns);
        const auto heft = construct_heft(*graph);
        auto incumbent = heft;
        SearchRun run(*graph, stop, seed);
        RregaTrace trace{heft, rows, row_cap, samples, sample_stride};
        rrega_search_with_population<true>(run, incumbent, rrega_population_size, rrega_elites, &trace);
        *stats = {run.evaluated, run.accepted, run.iterations, heft.value, incumbent.value,
                  elapsed_ns(begin), run.eval_ns, trace.rows_written, trace.samples_written};
        return ok;
    });
}

struct MpqgaIndividual {
    std::vector<Index> order;
    Tick value;
};

// The hash selects a short chain. Full order equality resolves collisions.
class MpqgaPopulation {
    std::vector<Index> head, link;

    std::size_t bucket(const std::vector<Index>& order) const {
        std::uint64_t hash = 14695981039346656037ULL;
        for (Index task : order) {
            hash ^= static_cast<std::uint64_t>(task);
            hash *= 1099511628211ULL;
        }
        return static_cast<std::size_t>(hash % head.size());
    }

public:
    std::vector<MpqgaIndividual> members;

    explicit MpqgaPopulation(Index target) : head(target, -1) {
        link.reserve(target);
        members.reserve(target);
    }

    bool contains(const std::vector<Index>& order) const {
        for (Index i = head[bucket(order)]; i >= 0; i = link[i]) {
            if (members[i].order == order) return true;
        }
        return false;
    }

    void push(std::vector<Index> order, Tick value) {
        const auto b = bucket(order);
        const auto slot = static_cast<Index>(members.size());
        members.push_back({std::move(order), value});
        link.push_back(head[b]);
        head[b] = slot;
    }

    void clear() {
        members.clear();
        link.clear();
        std::fill(head.begin(), head.end(), -1);
    }
};

bool mpqga_priority_data(SearchRun& run, std::vector<Tick>& top,
                         std::vector<Index>& level) {
    const Instance& g = run.g;
    const auto width = static_cast<std::size_t>(g.q) * g.q;
    const Index work_scale = g.q > 1 ? g.q - 1 : 1;
    const auto rank_scale = static_cast<double>(g.q) * work_scale;
    for (Index u = 0; u < g.n; ++u) {
        if (run.expired()) return false;
        if (g.incoming[u].empty()) continue;
        const auto row = static_cast<std::size_t>(u) * g.q;
        Tick work = 0;
        for (Index p = 0; p < g.q; ++p) work += g.work[row + p];
        // Work and communication use the HEFT rank's scale for priority ties.
        for (const Edge& edge : g.incoming[u]) {
            const double scaled_mean = rank_scale * g.edge_mean[edge.cost_offset / width];
            Tick comm = 0;
            if (scaled_mean < 0x1p48) {
                comm = static_cast<Tick>(std::round(scaled_mean));
            } else {
                // Recover the integer sum when the stored mean can lose a tick.
                const Tick* costs = g.transfer.data() + edge.cost_offset;
                for (Index p = 0; p < g.q; ++p) {
                    for (Index r = 0; r < g.q; ++r) {
                        if (p != r) comm += costs[static_cast<std::size_t>(p) * g.q + r];
                    }
                }
            }
            top[u] = std::max(top[u], top[edge.parent] + comm + work_scale * work);
            level[u] = std::max(level[u], level[edge.parent] + 1);
        }
    }
    return true;
}

template<class Later>
std::vector<Index> mpqga_ready_order(SearchRun& run, Later later) {
    const Instance& g = run.g;
    auto degree = ga_indegrees(g);
    std::vector<Index> ready, order;
    ready.reserve(g.n);
    order.reserve(g.n);
    for (Index u = 0; u < g.n; ++u) {
        if (degree[u] == 0) ready.push_back(u);
    }
    std::make_heap(ready.begin(), ready.end(), later);
    while (!ready.empty()) {
        if (run.expired()) return {};
        std::pop_heap(ready.begin(), ready.end(), later);
        const Index task = ready.back();
        ready.pop_back();
        order.push_back(task);
        for (Index child : g.outgoing[task]) {
            if (--degree[child] == 0) {
                ready.push_back(child);
                std::push_heap(ready.begin(), ready.end(), later);
            }
        }
    }
    return order;
}

std::vector<Index> mpqga_positions(const std::vector<Index>& order) {
    std::vector<Index> pos(order.size());
    for (std::size_t i = 0; i < order.size(); ++i) pos[order[i]] = static_cast<Index>(i);
    return pos;
}

Index mpqga_far_endpoint(const Instance& g, const std::vector<Index>& pos, Index task) {
    const Index current = pos[task];
    Index left = 0, right = g.n - 1;
    for (const Edge& edge : g.incoming[task]) left = std::max(left, pos[edge.parent] + 1);
    for (Index child : g.outgoing[task]) right = std::min(right, pos[child] - 1);
    // Moving d slots changes d + 1 genes when d > 0.
    return current - left >= right - current ? left : right;
}

void mpqga_relocate(std::vector<Index>& order, Index from, Index to) {
    if (to < from) std::rotate(order.begin() + to, order.begin() + from, order.begin() + from + 1);
    if (to > from) std::rotate(order.begin() + from, order.begin() + from + 1, order.begin() + to + 1);
}

Index mpqga_prefix_length(SearchRun& run, const std::vector<Index>& a,
                          const std::vector<Index>& b) {
    const Index n = run.g.n;
    Index first = 0;
    while (first < n && a[first] == b[first]) ++first;
    if (first == n) return 0;
    Index last = n - 1;
    while (a[last] == b[last]) --last;
    const Index low = std::max<Index>(1, first + 1);
    const Index high = std::min(n - 1, last);
    return low <= high ? run.uniform(low, high) : 0;
}

std::vector<Index> mpqga_crossover(const std::vector<Index>& parent,
                                   const std::vector<Index>& donor, Index cut) {
    if (cut == 0) return parent;
    std::vector<Index> child;
    child.reserve(parent.size());
    std::vector<bool> used(parent.size(), false);
    for (Index i = 0; i < cut; ++i) {
        child.push_back(parent[i]);
        used[parent[i]] = true;
    }
    for (Index task : donor) {
        if (!used[task]) child.push_back(task);
    }
    return child;
}

void mpqga_mutate(SearchRun& run, const MpqgaPopulation& next, std::vector<Index>& child) {
    const Instance& g = run.g;
    const auto pos = mpqga_positions(child);
    for (Index attempt = 0; attempt < g.n && !run.expired(); ++attempt) {
        const Index i = run.uniform(0, g.n - 1);
        Index successor = g.n;
        for (Index v : g.outgoing[child[i]]) successor = std::min(successor, pos[v]);
        if (i + 1 >= successor) continue;
        const Index j = run.uniform(i + 1, successor - 1);
        bool feasible = true;
        for (const Edge& edge : g.incoming[child[j]]) {
            if (pos[edge.parent] >= i) {
                feasible = false;
                break;
            }
        }
        if (!feasible) continue;
        std::swap(child[i], child[j]);
        if (!next.contains(child)) return;
        std::swap(child[i], child[j]);
    }
}

void mpqga_search(SearchRun& run, Plan& incumbent,
                  Index population_cap = std::numeric_limits<Index>::max()) {
    const Instance& g = run.g;
    if (g.n < 1 || g.n > std::numeric_limits<Index>::max() / 10 || run.expired()) return;
    const Index target = std::min(10 * g.n, population_cap);
    MpqgaPopulation population(target);
    Plan trial(g.n);
    auto add = [&](MpqgaPopulation& pool, std::vector<Index> order) {
        if (run.evaluate(trial, order, nullptr, nullptr, 0, eft, -1, -1, run.end) != ok) {
            return false;
        }
        ga_keep_improvement(run, incumbent, trial);
        pool.push(std::move(order), trial.value);
        return true;
    };

    // Blevel uses the exact shared HEFT ordering. Keep the seed orders for expansion.
    std::vector<std::vector<Index>> seeds;
    seeds.push_back(incumbent.order);
    if (!add(population, seeds[0])) return;
    std::vector<Tick> top(g.n, 0);
    std::vector<Index> level(g.n, 0);
    if (!mpqga_priority_data(run, top, level)) return;
    seeds.push_back(mpqga_ready_order(run, [&](Index a, Index b) {
        if (top[a] != top[b]) return top[a] > top[b];
        return a > b;
    }));
    if (seeds.back().empty()) return;
    if (!population.contains(seeds.back()) && !add(population, seeds.back())) return;
    seeds.push_back(mpqga_ready_order(run, [&](Index a, Index b) {
        if (level[a] != level[b]) return level[a] > level[b];
        const auto a_rank = static_cast<std::uint64_t>(g.rank[a]) + top[a];
        const auto b_rank = static_cast<std::uint64_t>(g.rank[b]) + top[b];
        if (a_rank != b_rank) return a_rank < b_rank;
        return a > b;
    }));
    if (seeds.back().empty()) return;
    if (!population.contains(seeds.back()) && !add(population, seeds.back())) return;

    const auto target_size = static_cast<std::size_t>(target);
    for (const auto& seed : seeds) {
        if (population.members.size() == target_size) break;
        const auto pos = mpqga_positions(seed);
        for (Index task = 0; task < g.n && population.members.size() < target_size; ++task) {
            if (run.expired()) return;
            const Index to = mpqga_far_endpoint(g, pos, task);
            if (to == pos[task]) continue;
            auto order = seed;
            mpqga_relocate(order, pos[task], to);
            if (!population.contains(order) && !add(population, std::move(order))) return;
        }
    }

    const Index retry_limit = std::max<Index>(32, 2 * g.n);
    Index unsuccessful = 0;
    // The initial population is generation zero. With no full replacements,
    // min(evaluated, target) is the number of completed initialization decodes.
    while (population.members.size() < target_size) {
        if (run.expired()) return;
        const auto last = static_cast<Index>(population.members.size()) - 1;
        auto order = population.members[run.uniform(0, last)].order;
        const Index task = run.uniform(0, g.n - 1);
        const auto pos = mpqga_positions(order);
        mpqga_relocate(order, pos[task], mpqga_far_endpoint(g, pos, task));
        if (unsuccessful < retry_limit) {
            if (population.contains(order)) {
                ++unsuccessful;
                continue;
            }
            unsuccessful = 0;
        }
        if (!add(population, std::move(order))) return;
    }

    if (run.expired()) return;
    MpqgaPopulation next(target);
    std::vector<long double> cumulative(target);
    Index stagnant = 0;
    while (stagnant < 1000 && !run.expired()) {
        Index elite = 0;
        Tick worst = population.members[0].value;
        for (Index i = 1; i < target; ++i) {
            const Tick value = population.members[i].value;
            if (value < population.members[elite].value) elite = i;
            worst = std::max(worst, value);
        }
        long double total = 0;
        for (Index i = 0; i < target; ++i) {
            total += static_cast<long double>(worst - population.members[i].value) + 1;
            cumulative[i] = total;
        }
        auto select = [&]() -> const std::vector<Index>& {
            const auto draw = run.random() * total;
            const auto found = std::upper_bound(cumulative.begin(), cumulative.end(), draw);
            const auto slot = found == cumulative.end() ? target - 1 : found - cumulative.begin();
            return population.members[slot].order;
        };

        const Tick generation_start = incumbent.value;
        next.clear();
        if (!add(next, population.members[elite].order)) return;
        while (next.members.size() < static_cast<std::size_t>(target)) {
            if (run.expired()) return;
            const auto& a = select();
            const auto& b = select();
            const Index cut = run.random() < 0.7 ? mpqga_prefix_length(run, a, b) : 0;
            for (Index child = 0; child < 2 && next.members.size() < static_cast<std::size_t>(target);
                 ++child) {
                if (run.expired()) return;
                auto order = child == 0 ? mpqga_crossover(a, b, cut) : mpqga_crossover(b, a, cut);
                if (run.random() < 0.35) mpqga_mutate(run, next, order);
                if (!add(next, std::move(order))) return;
            }
        }
        std::swap(population, next);
        ++run.iterations;
        stagnant = incumbent.value < generation_start ? 0 : stagnant + 1;
    }
}

void mpqga_v623(SearchRun& run, Plan& incumbent) {
    mpqga_search(run, incumbent, 64);
}
