Index vns_different_machine(SearchRun& run, Index current) {
    const Index draw = run.uniform(0, run.g.q - 2);
    return draw + (draw >= current);
}

bool vns_swap_machines(SearchRun& run, std::vector<Index>& assignment) {
    const auto& g = run.g;
    std::vector<Index> counts(g.q, 0);
    for (Index machine : assignment) ++counts[machine];

    // Each task owns one ticket for every legal partner. Each unordered pair
    // has two tickets, regardless of the sizes of its machine groups.
    std::uint64_t pair_count = 0;
    for (Index machine : assignment) pair_count += g.n - counts[machine];
    if (!pair_count) return false;
    auto ticket = std::uniform_int_distribution<std::uint64_t>(0, pair_count - 1)(run.rng);
    for (Index u = 0; u < g.n; ++u) {
        const Index machine = assignment[u];
        const auto partners = static_cast<std::uint64_t>(g.n - counts[machine]);
        if (ticket >= partners) {
            ticket -= partners;
            continue;
        }
        for (Index v = 0; v < g.n; ++v) {
            if (assignment[v] == machine) continue;
            if (ticket == 0) {
                std::swap(assignment[u], assignment[v]);
                return true;
            }
            --ticket;
        }
    }
    return false;
}

bool vns_relocate(SearchRun& run, const Plan& incumbent, std::vector<Index>& order,
                  std::vector<Index>& assignment) {
    struct Relocation {
        Index task, first, last;
    };
    const auto& g = run.g;
    const auto pos = positions(incumbent);
    std::vector<Relocation> movable;
    movable.reserve(g.n);
    for (Index u = 0; u < g.n; ++u) {
        if (run.expired()) return false;
        Index first = 0, last = g.n - 1;
        // Predecessors keep their positions after removal. Successors shift left.
        for (const auto& e : g.incoming[u]) first = std::max(first, pos[e.parent] + 1);
        for (Index v : g.outgoing[u]) last = std::min(last, pos[v] - 1);
        if (first < last) movable.push_back({u, first, last});
    }
    if (movable.empty()) return false;

    const auto move = movable[run.uniform(0, static_cast<Index>(movable.size()) - 1)];
    const Index from = pos[move.task];
    const Index draw = run.uniform(move.first, move.last - 1);
    const Index to = draw + (draw >= from);
    if (to < from) {
        std::rotate(order.begin() + to, order.begin() + from, order.begin() + from + 1);
    } else {
        std::rotate(order.begin() + from, order.begin() + from + 1, order.begin() + to + 1);
    }
    if (g.q > 1) {
        assignment[move.task] = vns_different_machine(run, assignment[move.task]);
    }
    return true;
}

void vns_descent(SearchRun& run, Plan& best, Plan& trial, std::vector<Index>& assignment,
                 Clock::time_point cutoff) {
    const auto& g = run.g;
    if (g.q < 2) return;
    assignment = best.machine;
    while (!run.expired(cutoff)) {
        bool improved = false;
        for (Index u = 0; u < g.n && !improved; ++u) {
            const Index original = assignment[u];
            for (Index target = 0; target < g.q; ++target) {
                if (target == original) continue;
                if (run.expired(cutoff)) return;
                assignment[u] = target;
                const Status status = run.evaluate(trial, best.order, &assignment, nullptr,
                                                   0, fixed, -1, -1, cutoff);
                if (status == deadline) return;
                if (status == ok && trial.value < best.value) {
                    std::swap(best, trial);
                    improved = true;
                    break;
                }
            }
            if (!improved) assignment[u] = original;
        }
        if (!improved) return;
    }
}

void vns_search(SearchRun& run, Plan& incumbent) {
    const auto& g = run.g;
    if (g.n == 0 || run.expired()) return;
    Plan shaken(g.n), trial(g.n);
    std::vector<Index> order, assignment;
    int neighborhood = 0, consecutive_empty = 0;
    while (!run.expired()) {
        order = incumbent.order;
        assignment = incumbent.machine;
        bool has_move = false;
        switch (neighborhood) {
        case 0:
            if (g.q > 1) {
                const Index u = run.uniform(0, g.n - 1);
                assignment[u] = vns_different_machine(run, assignment[u]);
                has_move = true;
            }
            break;
        case 1:
            has_move = vns_swap_machines(run, assignment);
            break;
        case 2:
            has_move = vns_relocate(run, incumbent, order, assignment);
            break;
        }
        if (run.expired()) return;
        neighborhood = (neighborhood + 1) % 3;
        if (!has_move) {
            if (++consecutive_empty == 3) return;
            continue;
        }
        consecutive_empty = 0;
        if (run.evaluate(shaken, order, &assignment, nullptr, 0, fixed) != ok) return;
        const auto cutoff = std::min(run.end, Clock::now() + std::chrono::milliseconds(12));
        vns_descent(run, shaken, trial, assignment, cutoff);
        ++run.iterations;
        if (shaken.value < incumbent.value) {
            std::swap(incumbent, shaken);
            ++run.accepted;
            neighborhood = 0;
        }
    }
}

bool lns_rebuild_order(SearchRun& run, const Plan& incumbent,
                       const std::vector<Index>& assignment, std::vector<Index>& order) {
    const auto& g = run.g;
    std::vector<std::size_t> remaining(g.n);
    std::vector<Index> next_survivor(g.n, -1), ready;
    for (Index u = 0; u < g.n; ++u) remaining[u] = g.incoming[u].size();

    // Add a construction-only chain in incumbent order. Count the extra edge
    // separately even when the real DAG already has the same edge.
    Index previous = -1;
    for (Index u : incumbent.order) {
        if (assignment[u] < 0) continue;
        if (previous >= 0) {
            next_survivor[previous] = u;
            ++remaining[u];
        }
        previous = u;
    }

    auto lower_priority = [&g](Index a, Index b) {
        if (g.rank[a] != g.rank[b]) return g.rank[a] < g.rank[b];
        return a > b;
    };
    ready.reserve(g.n);
    for (Index u = 0; u < g.n; ++u) {
        if (remaining[u] == 0) ready.push_back(u);
    }
    std::make_heap(ready.begin(), ready.end(), lower_priority);
    auto release = [&](Index v) {
        if (--remaining[v] == 0) {
            ready.push_back(v);
            std::push_heap(ready.begin(), ready.end(), lower_priority);
        }
    };

    order.clear();
    while (!ready.empty()) {
        if (run.expired()) return false;
        std::pop_heap(ready.begin(), ready.end(), lower_priority);
        const Index u = ready.back();
        ready.pop_back();
        order.push_back(u);
        for (Index v : g.outgoing[u]) release(v);
        if (next_survivor[u] >= 0) release(next_survivor[u]);
    }
    return order.size() == incumbent.order.size();
}

void lns_search(SearchRun& run, Plan& incumbent) {
    const Index n = run.g.n;
    if (n == 0 || run.expired()) return;
    const Index destroy_count = std::min(n, std::max<Index>(2, n / 10 + (n % 10 != 0)));
    Plan trial(n);
    std::vector<Index> pool(n), order, assignment;
    order.reserve(n);

    // Alternate uniform and high-finish-time destroy, with HEFT repair for both.
    bool high_finish = false;
    while (!run.expired()) {
        for (Index u = 0; u < n; ++u) pool[u] = u;
        Index pool_size = n;
        if (high_finish) {
            pool_size = destroy_count + std::min(destroy_count, n - destroy_count);
            std::partial_sort(pool.begin(), pool.begin() + pool_size, pool.end(),
                              [&incumbent](Index a, Index b) {
                if (incumbent.end[a] != incumbent.end[b]) return incumbent.end[a] > incumbent.end[b];
                return a < b;
            });
        }
        if (run.expired()) return;
        assignment = incumbent.machine;
        for (Index i = 0; i < destroy_count; ++i) {
            std::swap(pool[i], pool[run.uniform(i, pool_size - 1)]);
            assignment[pool[i]] = -1;
        }
        if (!lns_rebuild_order(run, incumbent, assignment, order)) return;
        if (run.evaluate(trial, order, &assignment, nullptr, 0, mixed) != ok) return;
        ++run.iterations;
        high_finish = !high_finish;
        if (trial.value < incumbent.value) {
            std::swap(incumbent, trial);
            ++run.accepted;
        }
    }
}
