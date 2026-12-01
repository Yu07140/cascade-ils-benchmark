// Included inside the search namespace after the shared v5.2.2 search helpers.
enum class CascadeV623Kick { pin, order, colocate };

void cascade_v623_relocate(SearchRun& run, const V522Signals& signals, std::vector<Index>& order) {
    struct Move { Index task, first, last; };
    const auto& g = run.g;
    auto pos = signals.pos;
    const Index count = run.uniform(2, 3);
    std::vector<bool> moved(g.n, false);
    std::vector<Move> moves;
    moves.reserve(g.n);
    for (Index step = 0; step < count; ++step) {
        moves.clear();
        for (Index u = 0; u < g.n; ++u) {
            if (run.expired()) return;
            if (!signals.critical[u] || moved[u]) continue;
            Index first = 0, last = g.n - 1;
            // After removal, each successor lies one position earlier.
            for (const auto& e : g.incoming[u]) first = std::max(first, pos[e.parent] + 1);
            for (Index child : g.outgoing[u]) last = std::min(last, pos[child] - 1);
            if (first < last) moves.push_back({u, first, last});
        }
        if (moves.empty()) break;
        const auto move = moves[run.uniform(0, static_cast<Index>(moves.size()) - 1)];
        const Index from = pos[move.task];
        const Index draw = run.uniform(move.first, move.last - 1);
        const Index to = draw + (draw >= from);
        if (to < from) {
            std::rotate(order.begin() + to, order.begin() + from, order.begin() + from + 1);
        } else {
            std::rotate(order.begin() + from, order.begin() + from + 1, order.begin() + to + 1);
        }
        for (Index i = std::min(from, to); i <= std::max(from, to); ++i) pos[order[i]] = i;
        moved[move.task] = true;
    }
}

Index cascade_v623_fast_target(SearchRun& run, Index task, Index current) {
    // Rank processors by this task's execution time. Break ties by processor ID.
    std::pair<Tick, Index> first{max_tick, run.g.q}, second = first;
    for (Index p = 0; p < run.g.q; ++p) {
        if (run.expired()) return -1;
        const auto candidate = std::make_pair(v522_work(run.g, task, p), p);
        if (candidate < first) {
            second = first;
            first = candidate;
        } else if (candidate < second) {
            second = candidate;
        }
    }
    if (first.second == current) return second.second;
    if (second.second == current) return first.second;
    return run.uniform(0, 1) == 0 ? first.second : second.second;
}

bool cascade_v623_perturb(SearchRun& run, const Plan& working, Plan& trial,
                          CascadeV623Kick kick) {
    const auto& g = run.g;
    const bool reorder = kick == CascadeV623Kick::order;
    if (run.expired() || (!reorder && g.q < 2)) return false;
    V522Signals signals(g);
    if (!signals.prepare(g, working, {run.end})) return false;

    Index cut = g.n;
    Mode mode = mixed;
    Index single_pin = -1;
    std::vector<Index> requested, reordered;
    if (reorder) {
        reordered = working.order;
        cascade_v623_relocate(run, signals, reordered);
        cut = static_cast<Index>(std::mismatch(working.order.begin(), working.order.end(),
                                               reordered.begin()).first - working.order.begin());
        mode = eft;
    } else {
        requested.assign(g.n, -1);
        auto pin = [&](Index u, Index processor) {
            requested[u] = processor;
            cut = std::min(cut, signals.pos[u]);
        };
        const Index count = run.uniform(1, 2);
        if (kick == CascadeV623Kick::pin) {
            std::vector<Index> tasks;
            for (Index u : working.order) {
                if (run.expired()) return false;
                if (signals.critical[u]) tasks.push_back(u);
            }
            const Index pins = std::min(count, static_cast<Index>(tasks.size()));
            for (Index i = 0; i < pins; ++i) {
                std::swap(tasks[i], tasks[run.uniform(i, static_cast<Index>(tasks.size()) - 1)]);
                const Index u = tasks[i];
                single_pin = cascade_v623_fast_target(run, u, working.machine[u]);
                if (single_pin < 0) return false;
                pin(u, single_pin);
            }
            if (pins == 1) mode = pin_then_eft;
        } else {
            struct EdgeKick { Tick cost; Index parent, child; };
            constexpr std::size_t pool_size = 4;
            std::vector<EdgeKick> pool;
            pool.reserve(pool_size);
            for (Index v : working.order) {
                if (run.expired()) return false;
                if (!signals.critical[v]) continue;
                for (const auto& e : g.incoming[v]) {
                    if (run.expired()) return false;
                    const Index u = e.parent;
                    if (!signals.critical[u] || working.machine[u] == working.machine[v]) continue;
                    const Tick cost = v522_transfer(g, e.cost_offset, working.machine[u],
                                                    working.machine[v]);
                    if (cost <= 0 || working.end[u] + cost != working.start[v]) continue;
                    const auto place = std::upper_bound(pool.begin(), pool.end(), cost,
                        [](Tick value, const EdgeKick& edge) { return value > edge.cost; });
                    const auto rank = place - pool.begin();
                    if (pool.size() == pool_size && place == pool.end()) continue;
                    if (pool.size() == pool_size) pool.pop_back();
                    pool.insert(pool.begin() + rank, {cost, u, v});
                }
            }
            for (Index step = 0; step < count && !pool.empty(); ++step) {
                const auto edge = pool[run.uniform(0, static_cast<Index>(pool.size()) - 1)];
                const Index target = working.machine[run.uniform(0, 1) == 0 ? edge.parent : edge.child];
                pin(edge.parent, target);
                pin(edge.child, target);
                // The next edge cannot overwrite either endpoint of this colocation.
                pool.erase(std::remove_if(pool.begin(), pool.end(), [&](const EdgeKick& other) {
                    return requested[other.parent] >= 0 || requested[other.child] >= 0;
                }), pool.end());
            }
            mode = fixed;
        }
    }
    if (cut == g.n || run.expired()) return false;
    if (mode == mixed) {
        // Replay checks requested machines on the retained prefix as well.
        for (Index i = 0; i < cut; ++i) requested[working.order[i]] = working.machine[working.order[i]];
    } else if (mode == fixed) {
        for (Index u = 0; u < g.n; ++u) {
            if (requested[u] < 0) requested[u] = working.machine[u];
        }
    }
    const auto prefix = save_prefix(g, working);
    const auto* assignment = mode == mixed || mode == fixed ? &requested : nullptr;
    const auto& order = reorder ? reordered : working.order;
    const Status status = run.evaluate(trial, order, assignment, &prefix, cut, mode, single_pin);
    return status == ok && !run.expired();
}

void cascade_ils_v623(SearchRun& run, Plan& best, bool allow_pin_descent) {
    const auto budget = run.end - Clock::now();
    if (budget <= Clock::duration::zero() || run.g.n == 0) return;
    const auto short_slice = budget / 16;
    const auto assign_slice = budget / 8;
    Plan working = best;
    Plan trial(run.g.n);

    auto keep_best = [&] {
        if (working.value < best.value) {
            best = working;
            ++run.accepted;
        }
    };
    auto descent = [&](auto search, auto slice, auto... args) {
        const auto global_accepted = run.accepted;
        search(run, working, Clock::now() + slice, args...);
        // Shared searches count working-plan improvements. Publish only best
        // updates at stage boundaries through the existing accepted counter.
        run.accepted = global_accepted;
        keep_best();
    };
    auto repair = [&] {
        descent(order_search, short_slice);
        if (allow_pin_descent) descent(pin_search, short_slice);
        descent(local_search, assign_slice, true);
    };

    repair();
    constexpr std::array<CascadeV623Kick, 3> rotation{
        CascadeV623Kick::pin, CascadeV623Kick::order, CascadeV623Kick::colocate
    };
    for (std::size_t round = 0; !run.expired(); ++round) {
        ++run.iterations;
        if (!cascade_v623_perturb(run, best, trial, rotation[round % rotation.size()])) continue;
        std::swap(working, trial);
        keep_best();
        repair();
    }
}
