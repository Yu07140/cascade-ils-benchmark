// Include at file scope, after the complete dag_core.cpp.
namespace {
namespace multistart {

void keep_best(SearchRun& run, Plan& best, const Plan& candidate,
               std::uint64_t* evolution_improvements = nullptr) {
    if (candidate.value >= best.value) return;
    best = candidate;
    ++run.accepted;
    if (evolution_improvements) ++*evolution_improvements;
}

Index population_size(const SearchRun& run, Tick seed_eval_ns, Index minimum) {
    constexpr Index cap = 40;
    const Tick affordable = time_left(Clock::now(), run.end) /
                            std::max<Tick>(1, seed_eval_ns) / 4;
    const auto size = static_cast<Index>(std::clamp<Tick>(affordable, minimum, cap));
    return size - size % 2;
}

std::vector<Index> random_topological_order(SearchRun& run) {
    const auto& g = run.g;
    std::vector<Index> degree(g.n), ready, order;
    ready.reserve(g.n);
    order.reserve(g.n);
    for (Index u = 0; u < g.n; ++u) {
        degree[u] = static_cast<Index>(g.incoming[u].size());
        if (degree[u] == 0) ready.push_back(u);
    }
    while (!ready.empty()) {
        if (run.expired()) break;
        const Index i = run.uniform(0, static_cast<Index>(ready.size()) - 1);
        const Index u = ready[i];
        ready[i] = ready.back();
        ready.pop_back();
        order.push_back(u);
        for (Index v : g.outgoing[u]) {
            if (--degree[v] == 0) ready.push_back(v);
        }
    }
    return order;
}

struct HgaMember {
    std::vector<Index> order;
    Tick value;
};

HgaMember hga_recode(const Plan& plan) {
    HgaMember member{plan.order, plan.value};
    // Positive task durations and nonnegative transfers put every parent first.
    std::sort(member.order.begin(), member.order.end(), [&](Index u, Index v) {
        return std::tie(plan.start[u], u) < std::tie(plan.start[v], v);
    });
    return member;
}

void hga_search(SearchRun& run, Plan& best, const Plan& seed, Tick seed_eval_ns,
                std::uint64_t& evolution_improvements) {
    if (run.g.n < 2 || run.expired()) return;
    const Index size = population_size(run, seed_eval_ns, 2);
    std::vector<HgaMember> population, next;
    population.reserve(size);
    next.reserve(size);
    population.push_back(hga_recode(seed));
    Plan trial(run.g.n);
    auto evaluate = [&](const std::vector<Index>& order, std::uint64_t* improvement) {
        if (run.expired() || run.evaluate(trial, order) != ok || run.expired()) return false;
        keep_best(run, best, trial, improvement);
        return true;
    };
    while (population.size() < static_cast<std::size_t>(size) && !run.expired()) {
        const auto order = random_topological_order(run);
        if (!evaluate(order, nullptr)) return;
        population.push_back(hga_recode(trial));
    }
    for (Index generation = 0; generation < 1000 && !run.expired(); ++generation) {
        std::shuffle(population.begin(), population.end(), run.rng);
        next.clear();
        for (Index i = 0; i < size; i += 2) {
            auto& first = population[i];
            auto& second = population[i + 1];
            const Index cut = run.uniform(1, run.g.n - 1);
            auto a = mpqga_crossover(first.order, second.order, cut);
            auto b = mpqga_crossover(second.order, first.order, cut);
            if (run.random() < 0.1) v522_relocate(run, a);
            if (run.random() < 0.1) v522_relocate(run, b);
            if (!evaluate(a, &evolution_improvements)) return;
            auto child_a = hga_recode(trial);
            if (!evaluate(b, &evolution_improvements)) return;
            auto child_b = hga_recode(trial);
            std::array<HgaMember*, 4> family{&first, &second, &child_a, &child_b};
            std::stable_sort(family.begin(), family.end(), [](const auto* x, const auto* y) {
                return x->value < y->value;
            });
            next.push_back(std::move(*family[0]));
            next.push_back(std::move(*family[1]));
        }
        population.swap(next);
        ++run.iterations;
    }
}

std::vector<double> encode_order(const std::vector<Index>& order) {
    std::vector<double> keys(order.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        keys[order[i]] = (order.size() - i - 0.5) / order.size();
    }
    return keys;
}

struct BrkgaMember {
    std::vector<double> keys;
    Plan plan;
};

void brkga_search(SearchRun& run, Plan& best, const Plan& seed, Tick seed_eval_ns,
                  std::uint64_t& evolution_improvements) {
    if (run.g.n < 2 || run.expired()) return;
    const Index size = population_size(run, seed_eval_ns, 4);
    const Index elites = std::max<Index>(1, (20 * size + 50) / 100);
    const Index mutants = std::max<Index>(1, (15 * size + 50) / 100);
    std::vector<BrkgaMember> population, next;
    population.reserve(size);
    next.reserve(size);
    population.push_back({encode_order(seed.order), seed});
    auto random_keys = [&] {
        std::vector<double> keys(run.g.n);
        for (auto& key : keys) key = run.random();
        return keys;
    };
    auto append = [&](std::vector<BrkgaMember>& target, std::vector<double> keys,
                      std::uint64_t* improvement = nullptr) {
        if (run.expired()) return false;
        const auto order = ranked_ready_order(run.g, keys);
        Plan trial(run.g.n);
        if (run.evaluate(trial, order) != ok || run.expired()) return false;
        keep_best(run, best, trial, improvement);
        target.push_back({std::move(keys), std::move(trial)});
        return true;
    };
    auto rank = [](std::vector<BrkgaMember>& members) {
        std::stable_sort(members.begin(), members.end(), [](const auto& a, const auto& b) {
            return a.plan.value < b.plan.value;
        });
    };
    while (population.size() < static_cast<std::size_t>(size) && !run.expired()) {
        if (!append(population, random_keys())) return;
    }
    rank(population);
    Index stagnant = 0;
    while (!run.expired()) {
        if (stagnant == 8) {
            population.erase(population.begin() + 1, population.end());
            while (population.size() < static_cast<std::size_t>(size)) {
                if (!append(population, random_keys())) return;
            }
            rank(population);
            stagnant = 0;
        }
        const Tick previous_global = best.value;
        const Tick previous = population.front().plan.value;
        next.clear();
        next.insert(next.end(), population.begin(), population.begin() + elites);
        for (Index i = 0; i < mutants && !run.expired(); ++i) {
            if (!append(next, random_keys())) return;
        }
        while (next.size() < static_cast<std::size_t>(size) && !run.expired()) {
            const auto& elite = population[run.uniform(0, elites - 1)].keys;
            const auto& other = population[run.uniform(elites, size - 1)].keys;
            std::vector<double> keys(run.g.n);
            for (Index u = 0; u < run.g.n; ++u) {
                keys[u] = run.random() < 0.70 ? elite[u] : other[u];
            }
            if (!append(next, std::move(keys), &evolution_improvements)) return;
        }
        if (run.expired()) return;
        rank(next);
        if (next.front().plan.value < previous_global) {
            Plan refined = next.front().plan;
            const auto now = Clock::now();
            const auto accepted = run.accepted;
            const auto iterations = run.iterations;
            local_search(run, refined, now + (run.end - now) / 10, true);
            run.accepted = accepted;
            run.iterations = iterations;
            keep_best(run, best, refined);
        }
        stagnant = next.front().plan.value < previous ? 0 : stagnant + 1;
        population.swap(next);
        ++run.iterations;
    }
}

} // namespace multistart
} // namespace

DAG_EXPORT Index tournament_multistart(
    const Instance* graph, Index arm, std::uint64_t seed, Tick ns,
    const Index* start_order, const Index* start_machine, Output* winner,
    TournamentStats* stats, std::uint64_t* evolution_improvements) noexcept {
    if (evolution_improvements) *evolution_improvements = 0;
    return guarded([&]() -> Index {
        const auto begin = Clock::now();
        if (!graph || !start_order || !start_machine || !winner || !stats ||
            !winner->order || !winner->machine || !winner->start || !winner->end ||
            arm < 0 || arm > 19) return invalid;
        const auto stop = begin + std::chrono::nanoseconds(
            std::clamp<Tick>(ns, 0, time_left(begin, Clock::time_point::max())));

        // Always materialize the fallback, even if the search budget is exhausted.
        Plan best(graph->n);
        auto out = best.output();
        const Status initial = replay(*graph, start_order, start_machine, 0, nullptr,
                                      fixed, -1, nullptr, -1, TimeLimit{begin, -1}, out);
        if (initial != ok) return initial;
        best.value = out.value;
        const auto init = elapsed_ns(begin);
        SearchRun run(*graph, stop, seed);
        std::uint64_t evolved = 0;
        if (arm != 0 && !run.expired()) {
            Plan plan = best;
            switch (arm) {
                case 1: plan = construct_mpeft(*graph); break;
                case 2: ils_search(run, plan); break;
                case 3: vns_search(run, plan); break;
                case 4: lns_search(run, plan); break;
                case 5: mpqga_search(run, plan); break;
                case 6: rrega_search(run, plan); break;
                case 7:
                case 18:
                case 19: {
                    if (run.evaluate(plan, best.order) != ok || run.expired()) break;
                    const Tick seed_eval_ns = run.eval_ns;
                    multistart::keep_best(run, best, plan);
                    if (arm == 7) order_search(run, plan, stop);
                    if (arm == 18) multistart::hga_search(run, best, plan, seed_eval_ns, evolved);
                    if (arm == 19) multistart::brkga_search(run, best, plan, seed_eval_ns, evolved);
                    break;
                }
                case 8: local_search(run, plan, stop, true); break;
                case 9: pin_search(run, plan, stop); break;
                case 10: {
                    const auto ready = Clock::now();
                    const auto middle = ready + (stop - ready) / 2;
                    order_search(run, plan, middle);
                    local_search(run, plan, stop, true);
                    break;
                }
                case 11: plan = construct_predictive(*graph, false); break;
                case 12: plan = construct_predictive(*graph, true); break;
                case 13: vns_v623(run, plan); break;
                case 14: lns_v623(run, plan); break;
                case 15: mpqga_v623(run, plan); break;
                case 16: cascade_ils_v623(run, plan, false); break;
                case 17: cascade_ils_v623(run, plan, true); break;
            }
            if (plan.value < best.value) best = std::move(plan);
        }
        copy_plan(best, *winner);
        if (evolution_improvements) *evolution_improvements = evolved;
        *stats = {run.evaluated, run.accepted, run.iterations, elapsed_ns(begin), init, run.eval_ns};
        return ok;
    });
}
