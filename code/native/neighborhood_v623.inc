// Included inside dag_core.cpp's anonymous namespace, after neighborhood_search.inc.

struct LnsV623Neighborhoods {
    V522Signals signals;
    std::vector<Index> critical;
    std::vector<std::tuple<Tick, Index, Index>> hot;

    explicit LnsV623Neighborhoods(const Instance& g) : signals(g) {}

    bool prepare(SearchRun& run, const Plan& plan) {
        const auto& g = run.g;
        signals = V522Signals(g);
        if (!signals.prepare(g, plan, {run.end})) return false;
        critical.clear();
        hot.clear();
        for (Index v = 0; v < g.n; ++v) {
            if (run.expired()) return false;
            if (signals.critical[v]) critical.push_back(v);
            for (const auto& e : g.incoming[v]) {
                if (run.expired()) return false;
                const Index u = e.parent;
                if (plan.machine[u] == plan.machine[v]) continue;
                const Tick cost = v522_transfer(g, e.cost_offset, plan.machine[u], plan.machine[v]);
                if (cost == 0) continue;
                // Keep the eight highest realized cross-machine costs, then task IDs.
                const auto edge = std::make_tuple(-cost, u, v);
                const auto at = std::lower_bound(hot.begin(), hot.end(), edge);
                if (hot.size() == 8 && at == hot.end()) continue;
                hot.insert(at, edge);
                if (hot.size() > 8) hot.pop_back();
            }
        }
        return !run.expired();
    }
};

bool lns_v623_destroy(SearchRun& run, const Plan& plan, const LnsV623Neighborhoods& neighborhoods,
                      const V522Outgoing& outgoing, Index count, bool cross_comm,
                      std::vector<Index>& assignment) {
    const auto& g = run.g;
    assignment = plan.machine;
    cross_comm = cross_comm && !neighborhoods.hot.empty();
    // Queue order is (priority, negative distance, negative task ID).
    std::priority_queue<std::tuple<Tick, Index, Index>> frontier;
    if (cross_comm) {
        const auto& edge = neighborhoods.hot[run.uniform(
            0, static_cast<Index>(neighborhoods.hot.size()) - 1)];
        frontier.emplace(max_tick, 0, -std::get<1>(edge));
        frontier.emplace(max_tick, 0, -std::get<2>(edge));
    } else {
        const auto& critical = neighborhoods.critical;
        frontier.emplace(max_tick, 0, -critical[run.uniform(0, static_cast<Index>(critical.size()) - 1)]);
    }

    Index next_seed = run.uniform(0, g.n - 1);
    while (count > 0) {
        if (run.expired()) return false;
        if (frontier.empty()) {
            // A DAG component can be smaller than the requested destroy set.
            const Index u = plan.order[next_seed];
            if (++next_seed == g.n) next_seed = 0;
            if (assignment[u] >= 0) frontier.emplace(max_tick, 0, -u);
            continue;
        }
        const Index distance = std::get<1>(frontier.top());
        const Index u = -std::get<2>(frontier.top());
        frontier.pop();
        if (assignment[u] < 0) continue;
        assignment[u] = -1;
        if (--count == 0) return true;

        auto push_neighbor = [&](Index a, Index b, Index v, std::size_t offset) {
            if (assignment[v] < 0) return;
            Tick priority = neighborhoods.signals.critical[v];
            if (cross_comm) {
                priority = plan.machine[a] == plan.machine[b] ? 0
                    : v522_transfer(g, offset, plan.machine[a], plan.machine[b]);
            }
            frontier.emplace(priority, distance - 1, -v);
        };
        for (const auto& e : g.incoming[u]) {
            if (run.expired()) return false;
            push_neighbor(e.parent, u, e.parent, e.cost_offset);
        }
        for (const auto& edge : outgoing[u]) {
            if (run.expired()) return false;
            push_neighbor(u, edge.first, edge.first, edge.second);
        }
    }
    return true;
}

bool lns_v623_order(SearchRun& run, const Plan& plan, const std::vector<Index>& assignment,
                    std::vector<Index>& order) {
    const auto& g = run.g;
    std::vector<std::size_t> remaining(g.n);
    std::vector<Index> next_survivor(g.n, -1), ready;
    ready.reserve(g.n);
    for (Index u = 0; u < g.n; ++u) remaining[u] = g.incoming[u].size();

    // The survivor chain preserves relative order. Count its edges separately
    // from real DAG edges, as in the original LNS reconstruction.
    Index previous = -1;
    for (Index u : plan.order) {
        if (assignment[u] < 0) continue;
        if (previous >= 0) {
            next_survivor[previous] = u;
            ++remaining[u];
        }
        previous = u;
    }
    for (Index u = 0; u < g.n; ++u) {
        if (remaining[u] == 0) ready.push_back(u);
    }
    auto release = [&](Index v) {
        if (--remaining[v] == 0) ready.push_back(v);
    };

    order.clear();
    while (!ready.empty()) {
        if (run.expired()) return false;
        // At most one survivor is ready. Random choice interleaves it with
        // ready destroyed tasks and randomizes the order of those tasks.
        const Index i = run.uniform(0, static_cast<Index>(ready.size()) - 1);
        const Index u = ready[i];
        ready[i] = ready.back();
        ready.pop_back();
        order.push_back(u);
        for (Index v : g.outgoing[u]) {
            if (run.expired()) return false;
            release(v);
        }
        if (next_survivor[u] >= 0) release(next_survivor[u]);
    }
    return order.size() == plan.order.size() && !run.expired();
}

bool lns_v623_rank2(SearchRun& run, const Plan& repaired, Index cut,
                    std::vector<Index>& assignment, Plan& trial) {
    const auto& g = run.g;
    const Index pivot = repaired.order[cut];
    auto prefix = save_prefix(g, repaired);
    std::vector<Slot> slots;
    std::pair<Tick, Index> second{max_tick, g.q};
    for (Index p = 0; p < g.q; ++p) {
        if (p == repaired.machine[pivot]) continue;
        if (run.expired()) return false;
        const Tick ready = v522_ready(g, repaired, pivot, p, {run.end});
        slots.clear();
        for (const auto& slot : prefix.calendar[p]) {
            if (run.expired()) return false;
            if (slot.position < cut) slots.push_back(slot);
        }
        const Tick finish = earliest_slot(slots, ready, v522_work(g, pivot, p));
        second = std::min(second, std::make_pair(finish, p));
    }
    for (Index i = 0; i < cut; ++i) {
        const Index u = repaired.order[i];
        assignment[u] = repaired.machine[u];
    }
    // At the identical decode prefix, force the best machine other than the
    // EFT winner. The remaining destroyed tasks still choose EFT in mixed replay.
    assignment[pivot] = second.second;
    return run.evaluate(trial, repaired.order, &assignment, &prefix, cut, mixed) == ok;
}

void lns_v623(SearchRun& run, Plan& incumbent) {
    const auto& g = run.g;
    if (g.n == 0 || run.expired()) return;
    V522Outgoing outgoing(g.n);
    for (Index v = 0; v < g.n; ++v) {
        for (const auto& e : g.incoming[v]) {
            if (run.expired()) return;
            outgoing[e.parent].emplace_back(v, e.cost_offset);
        }
    }
    LnsV623Neighborhoods neighborhoods(g);
    Plan repaired(g.n), forced(g.n);
    std::vector<Index> assignment, order, destroyed_positions;
    order.reserve(g.n);
    constexpr Index percentages[] = {5, 10, 15, 20};
    const Index phase = run.uniform(0, 3);
    Index round = 0;
    bool refresh = true;
    while (!run.expired()) {
        if (refresh && !neighborhoods.prepare(run, incumbent)) return;
        const Index percent = percentages[(phase + round / 2) % 4];
        const Index size = static_cast<Index>((static_cast<std::int64_t>(g.n) * percent + 99) / 100);
        const Index count = std::min(g.n, std::max<Index>(2, size));
        if (!lns_v623_destroy(run, incumbent, neighborhoods, outgoing, count, round % 2 != 0,
                              assignment) ||
            !lns_v623_order(run, incumbent, assignment, order)) return;
        if (run.evaluate(repaired, order, &assignment, nullptr, 0, mixed) != ok) return;

        // Alternate rank-2 trials over ratio pairs, reversing the pattern each
        // full ratio cycle. Always try one when the EFT repair copies the incumbent.
        const bool duplicate = repaired.order == incumbent.order && repaired.machine == incumbent.machine;
        const bool try_rank2 = g.q > 1 && (duplicate || (round / 8 + round / 2) % 2 == 0);
        Plan* best = &repaired;
        if (try_rank2) {
            destroyed_positions.clear();
            Index cut = -1;
            // Prefer the first destroyed critical task in the rebuilt order.
            for (Index i = 0; i < g.n; ++i) {
                const Index u = order[i];
                if (assignment[u] >= 0) continue;
                if (neighborhoods.signals.critical[u]) {
                    cut = i;
                    break;
                }
                destroyed_positions.push_back(i);
            }
            if (cut < 0) {
                cut = destroyed_positions[run.uniform(0, static_cast<Index>(destroyed_positions.size()) - 1)];
            }
            if (lns_v623_rank2(run, repaired, cut, assignment, forced) && forced.value < best->value) {
                best = &forced;
            }
        }
        ++run.iterations;
        refresh = best->value < incumbent.value;
        if (refresh) {
            std::swap(incumbent, *best);
            ++run.accepted;
        }
        round = (round + 1) % 16;
    }
}

bool vns_v623_vnd_move(SearchRun& run, Plan& plan, Plan& trial, int neighborhood,
                       Clock::time_point cutoff) {
    const auto& g = run.g;
    if (run.expired(cutoff) || (neighborhood != 0 && g.q < 2)) return false;
    auto order = plan.order;
    auto assignment = plan.machine;
    auto improve = [&]() {
        if (run.evaluate(trial, order, &assignment, nullptr, 0, fixed, -1, -1, cutoff) == ok &&
            trial.value < plan.value) {
            std::swap(plan, trial);
            return true;
        }
        return false;
    };

    if (neighborhood == 0) {
        // Adjacent topological exchange with the assignment held fixed.
        if (g.n < 2) return false;
        Index left = run.uniform(0, g.n - 2);
        for (Index i = 0; i < g.n - 1; ++i) {
            if (run.expired(cutoff)) return false;
            const Index u = order[left], v = order[left + 1];
            const auto& parents = g.incoming[v];
            if (std::none_of(parents.begin(), parents.end(), [u](const Edge& e) { return e.parent == u; })) {
                std::swap(order[left], order[left + 1]);
                if (improve()) return true;
                std::swap(order[left], order[left + 1]);
            }
            if (++left == g.n - 1) left = 0;
        }
    } else if (neighborhood == 1) {
        // Single-task reassignment with the order held fixed.
        Index u = run.uniform(0, g.n - 1);
        for (Index i = 0; i < g.n; ++i) {
            const Index original = assignment[u];
            for (Index p = 0; p < g.q; ++p) {
                if (run.expired(cutoff)) return false;
                if (p == original) continue;
                assignment[u] = p;
                if (improve()) return true;
            }
            assignment[u] = original;
            if (++u == g.n) u = 0;
        }
    } else {
        // Exchange two tasks' distinct machines at fixed order. Rotate the
        // task-ID scan, then visit each unordered pair at most once.
        if (g.n < 2 || std::all_of(assignment.begin(), assignment.end(), [&](Index p) {
                return p == assignment.front();
            })) return false;
        Index u = run.uniform(0, g.n - 1);
        for (Index i = 0; i < g.n - 1; ++i) {
            Index v = u;
            for (Index j = i + 1; j < g.n; ++j) {
                if (run.expired(cutoff)) return false;
                if (++v == g.n) v = 0;
                if (assignment[u] == assignment[v]) continue;
                std::swap(assignment[u], assignment[v]);
                if (improve()) return true;
                std::swap(assignment[u], assignment[v]);
            }
            if (++u == g.n) u = 0;
        }
    }
    return false;
}

void vns_v623(SearchRun& run, Plan& incumbent) {
    const auto& g = run.g;
    if (g.n == 0 || run.expired()) return;
    Plan shaken(g.n), trial(g.n);
    std::vector<Index> order, assignment;
    int neighborhood = 0, consecutive_empty = 0;
    while (!run.expired()) {
        const auto cutoff = std::min(run.end, Clock::now() + std::chrono::milliseconds(12));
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
        neighborhood = (neighborhood + 1) % 3;
        if (!has_move) {
            if (++consecutive_empty == 3) return;
            continue;
        }
        consecutive_empty = 0;
        if (run.evaluate(shaken, order, &assignment, nullptr, 0, fixed, -1, -1, cutoff) != ok) continue;
        for (int level = 0; level < 3 && !run.expired(cutoff);) {
            const auto scan_end = std::min(cutoff, Clock::now() + std::chrono::milliseconds(4));
            if (vns_v623_vnd_move(run, shaken, trial, level, scan_end)) level = 0;
            else ++level;
        }
        ++run.iterations;
        if (shaken.value < incumbent.value) {
            std::swap(incumbent, shaken);
            ++run.accepted;
            neighborhood = 0;
        }
    }
}
