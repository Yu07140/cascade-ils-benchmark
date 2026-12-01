} // namespace

#include <array>
#include <map>

namespace {

struct V522Stop {
    Clock::time_point cutoff;
    bool expired() const { return Clock::now() >= cutoff; }
};

struct V522Signals {
    std::vector<Index> pos, previous;
    std::vector<std::vector<Index>> calendar;
    std::vector<bool> critical;

    explicit V522Signals(const Instance& g)
        : previous(g.n, -1), calendar(g.q), critical(g.n, false) {}

    bool prepare(const Instance& g, const Plan& plan, V522Stop stop) {
        if (stop.expired()) return false;
        pos = positions(plan);
        std::vector<Index> stack;
        for (Index u = 0; u < g.n; ++u) {
            if (stop.expired()) return false;
            calendar[plan.machine[u]].push_back(u);
            if (plan.end[u] == plan.value) {
                critical[u] = true;
                stack.push_back(u);
            }
        }
        for (auto& row : calendar) {
            if (stop.expired()) return false;
            std::sort(row.begin(), row.end(), [&](Index u, Index v) {
                return std::make_pair(plan.start[u], u) < std::make_pair(plan.start[v], v);
            });
            for (std::size_t i = 1; i < row.size(); ++i) previous[row[i]] = row[i-1];
        }
        auto mark = [&](Index u) {
            if (!critical[u]) {
                critical[u] = true;
                stack.push_back(u);
            }
        };
        while (!stack.empty()) {
            if (stop.expired()) return false;
            const Index v = stack.back();
            stack.pop_back();
            const Index u = previous[v];
            if (u >= 0 && plan.end[u] == plan.start[v]) mark(u);
            for (const auto& e : g.incoming[v]) {
                if (stop.expired()) return false;
                const auto offset = e.cost_offset + static_cast<std::size_t>(plan.machine[e.parent])*g.q
                                  + plan.machine[v];
                if (plan.end[e.parent] + g.transfer[offset] == plan.start[v]) mark(e.parent);
            }
        }
        return !stop.expired();
    }
};

Tick v522_work(const Instance& g, Index u, Index p) {
    return g.work[static_cast<std::size_t>(u)*g.q+p];
}

Tick v522_transfer(const Instance& g, std::size_t offset, Index p, Index r) {
    return g.transfer[offset + static_cast<std::size_t>(p)*g.q+r];
}

Tick v522_ready(const Instance& g, const Plan& plan, Index v, Index target, V522Stop stop) {
    Tick ready = 0;
    for (const auto& e : g.incoming[v]) {
        if (stop.expired()) return 0;
        const auto offset = e.cost_offset + static_cast<std::size_t>(plan.machine[e.parent])*g.q + target;
        ready = std::max(ready, plan.end[e.parent] + g.transfer[offset]);
    }
    return ready;
}

struct V522OrderAction {
    std::array<Tick, 4> quality;
    Index left, right;
};

std::vector<V522OrderAction> v522_order_catalog(const Instance& g, const Plan& plan, V522Stop stop) {
    V522Signals signals(g);
    if (!signals.prepare(g, plan, stop)) return {};
    auto can_pull = [&](Index v, Index left) {
        // In a topological order, crossing an ancestor necessarily crosses
        // a direct predecessor on the same path to v.
        for (const auto& e : g.incoming[v]) {
            if (stop.expired() || signals.pos[e.parent] >= left) return false;
        }
        return true;
    };
    std::vector<V522OrderAction> moves;
    for (Index v = 0; v < g.n; ++v) {
        if (stop.expired()) return {};
        const Index u = signals.previous[v];
        if (u < 0) continue;
        const Index left = signals.pos[u], right = signals.pos[v];
        if (right <= left+1 || !can_pull(v, left)) continue;
        const Tick ready = v522_ready(g, plan, v, plan.machine[v], stop);
        const Tick wait = std::max(Tick{0}, std::min(plan.end[u], plan.start[v])
                                         - std::max(plan.start[u], ready));
        moves.push_back({{signals.critical[v], wait, plan.start[v]-ready, -1}, left, right});
    }
    for (Index left = 0; left < g.n-1; ++left) {
        if (stop.expired()) return {};
        const Index u = plan.order[left], v = plan.order[left+1];
        if (!can_pull(v, left)) continue;
        const Index p = plan.machine[u];
        Tick start = v522_ready(g, plan, v, p, stop);
        const Tick duration = v522_work(g, v, p);
        for (Index task : signals.calendar[p]) {
            if (stop.expired()) return {};
            if (signals.pos[task] >= left) continue;
            if (start + duration <= plan.start[task]) break;
            start = std::max(start, plan.end[task]);
        }
        const Tick finish = start + duration;
        if (std::make_pair(finish, p) < std::make_pair(plan.end[v], plan.machine[v])) {
            moves.push_back({{signals.critical[u] || signals.critical[v], plan.end[v]-finish, 0, -1},
                             left, left+1});
        }
    }
    if (stop.expired()) return {};
    std::stable_sort(moves.begin(), moves.end(), [](const auto& a, const auto& b) {
        return a.quality > b.quality;
    });
    return moves;
}

using V522Outgoing = std::vector<std::vector<std::pair<Index, std::size_t>>>;

bool v522_hot_edges(const Instance& g, const Plan& plan, const V522Signals& signals,
                    V522Stop stop, std::vector<std::pair<Index, Index>>& hot,
                    V522Outgoing& outgoing) {
    struct HotEdge {
        std::pair<bool, Tick> quality;
        std::pair<Index, Index> edge;
    };
    // Keep only the first 48 in the legacy stable descending order.
    std::vector<HotEdge> ranked;
    ranked.reserve(48);
    const auto width = static_cast<std::size_t>(g.q)*g.q;
    std::size_t offset = 0;
    for (const auto& edge : g.edges) {
        if (stop.expired()) return false;
        const auto u = edge.first, v = edge.second;
        HotEdge candidate{{signals.critical[v], v522_transfer(g, offset, plan.machine[u], plan.machine[v])},
                          edge};
        outgoing[u].emplace_back(v, offset);
        offset += width;
        auto place = std::upper_bound(ranked.begin(), ranked.end(), candidate,
            [](const HotEdge& a, const HotEdge& b) { return a.quality > b.quality; });
        if (place == ranked.end() && ranked.size() == 48) continue;
        const auto rank = place-ranked.begin();
        if (ranked.size() == 48) ranked.pop_back();
        ranked.insert(ranked.begin()+rank, candidate);
    }
    for (const auto& entry : ranked) hot.push_back(entry.edge);
    return !stop.expired();
}

struct V522MapAction {
    Tick score;
    Index u, v;
    Index target, other;
};

std::vector<V522MapAction> v522_map_catalog(const Instance& g, const Plan& plan,
                                            const V522Signals& signals, V522Stop stop) {
    if (g.q == 1 || stop.expired()) return {};
    std::vector<std::pair<Index, Index>> hot;
    V522Outgoing outgoing(g.n);
    if (!v522_hot_edges(g, plan, signals, stop, hot, outgoing)) return {};
    std::vector<std::pair<Index, Index>> groups;
    for (Index u = 0; u < g.n; ++u) {
        if (stop.expired()) return {};
        if (signals.critical[u]) groups.emplace_back(u, -1);
    }
    for (const auto& edge : hot) {
        groups.emplace_back(edge.first, -1);
        groups.emplace_back(edge.second, -1);
        groups.emplace_back(std::min(edge.first, edge.second), std::max(edge.first, edge.second));
    }
    std::sort(groups.begin(), groups.end());
    groups.erase(std::unique(groups.begin(), groups.end()), groups.end());

    std::vector<V522MapAction> moves;
    std::map<std::array<Index, 3>, std::size_t> seen;
    for (const auto& group : groups) {
        if (stop.expired()) return {};
        const Index u = group.first, v = group.second;
        // Collect each eligible incident edge once. A joint edge is eligible
        // based on the original group, including endpoints already at target.
        struct Incident { Index parent, child; std::size_t offset; };
        std::vector<Incident> incident;
        for (Index task : {u, v}) {
            if (task < 0) continue;
            for (const auto& e : g.incoming[task]) {
                if (stop.expired()) return {};
                if (signals.critical[task] || (task == v && e.parent == u)) {
                    incident.push_back({e.parent, task, e.cost_offset});
                }
            }
            for (const auto& edge : outgoing[task]) {
                if (stop.expired()) return {};
                const Index child = edge.first;
                if (child != u && child != v && signals.critical[child]) {
                    incident.push_back({task, child, edge.second});
                }
            }
        }
        for (Index target = 0; target < g.q; ++target) {
            if (stop.expired()) return {};
            const bool change_u = plan.machine[u] != target;
            const bool change_v = v >= 0 && plan.machine[v] != target;
            if (!change_u && !change_v) continue;
            const Index first = change_u ? u : v;
            const Index second = change_u && change_v ? v : -1;
            const Tick work = v522_work(g, first, target)-v522_work(g, first, plan.machine[first])
                + (second < 0 ? 0 : v522_work(g, second, target)-v522_work(g, second, plan.machine[second]));
            Tick diff = 0;
            for (const auto& edge : incident) {
                if (stop.expired()) return {};
                const Index a = edge.parent, b = edge.child;
                const Index p = plan.machine[a], q = plan.machine[b];
                diff += v522_transfer(g, edge.offset, p, q)
                     - v522_transfer(g, edge.offset, (a == first || a == second) ? target : p,
                                                     (b == first || b == second) ? target : q);
            }
            const bool critical = signals.critical[first] || (second >= 0 && signals.critical[second]);
            const Tick score = diff - std::max(Tick{0}, work) + (critical ? std::max(Tick{0}, -work) : 0);
            const auto result = seen.emplace(std::array<Index, 3>{first, second, target}, moves.size());
            if (result.second) {
                moves.push_back({score, first, second, target, second < 0 ? -1 : target});
            } else {
                auto& existing = moves[result.first->second].score;
                existing = std::max(existing, score);
            }
        }
    }
    if (stop.expired()) return {};
    std::stable_sort(moves.begin(), moves.end(), [](const auto& a, const auto& b) {
        return a.score > b.score;
    });
    return moves;
}

std::vector<V522MapAction> v522_blocker_catalog(const Instance& g, const Plan& plan,
                                                const V522Signals& signals,
                                                const std::vector<V522MapAction>& base, V522Stop stop) {
    std::map<std::array<Index, 4>, Tick> extra;
    const auto limit = std::min<std::size_t>(base.size(), 96);
    for (std::size_t i = 0; i < limit && extra.size() < 24; ++i) {
        if (stop.expired()) return {};
        const auto& move = base[i];
        if (move.v >= 0) continue;
        const Index u = move.u, q = move.target, p = plan.machine[u];
        const Tick ready = v522_ready(g, plan, u, q, stop);
        const Tick finish = ready + v522_work(g, u, q);
        if (finish >= plan.end[u] && move.score <= 0) continue;
        const auto& calendar = signals.calendar[q];
        auto it = std::lower_bound(calendar.begin(), calendar.end(), ready,
                                   [&](Index v, Tick time) { return plan.start[v] < time; });
        if (it != calendar.begin()) --it;
        for (; it != calendar.end(); ++it) {
            if (stop.expired()) return {};
            const Index v = *it;
            if (plan.start[v] >= finish) break;
            if (plan.end[v] <= ready || signals.pos[v] >= signals.pos[u]) continue;
            const auto key = u < v ? std::array<Index, 4>{u, v, q, p}
                                   : std::array<Index, 4>{v, u, p, q};
            const Tick score = move.score + std::min(plan.end[v], finish) - std::max(plan.start[v], ready)
                             + v522_work(g, v, q) - v522_work(g, v, p);
            const auto result = extra.emplace(key, score);
            if (!result.second) result.first->second = std::max(result.first->second, score);
            break;
        }
    }
    std::vector<V522MapAction> moves;
    for (auto it = extra.rbegin(); it != extra.rend(); ++it) {
        const auto& key = it->first;
        moves.push_back({it->second, key[0], key[1], key[2], key[3]});
    }
    std::stable_sort(moves.begin(), moves.end(), [](const auto& a, const auto& b) {
        return a.score > b.score;
    });
    return moves;
}

struct V522PinAction {
    Tick score;
    Index cut, processor;
};

std::vector<V522PinAction> v522_pin_catalog(const Instance& g, const Plan& plan, V522Stop stop) {
    if (g.q == 1 || stop.expired()) return {};
    V522Signals signals(g);
    if (!signals.prepare(g, plan, stop)) return {};
    std::vector<std::pair<Index, Index>> hot;
    V522Outgoing outgoing(g.n);
    if (!v522_hot_edges(g, plan, signals, stop, hot, outgoing)) return {};
    auto tasks = signals.critical;
    for (const auto& edge : hot) tasks[edge.first] = tasks[edge.second] = true;
    std::vector<V522PinAction> moves;
    for (Index v = 0; v < g.n; ++v) {
        if (stop.expired()) return {};
        if (!tasks[v]) continue;
        const Index old = plan.machine[v];
        for (Index p = 0; p < g.q; ++p) {
            if (stop.expired()) return {};
            if (p == old) continue;
            Tick diff = 0;
            if (signals.critical[v]) {
                for (const auto& e : g.incoming[v]) {
                    if (stop.expired()) return {};
                    const Index u = e.parent;
                    diff += v522_transfer(g, e.cost_offset, plan.machine[u], old)
                         - v522_transfer(g, e.cost_offset, plan.machine[u], p);
                }
            }
            for (const auto& edge : outgoing[v]) {
                if (stop.expired()) return {};
                const Index w = edge.first;
                if (signals.critical[w]) {
                    diff += v522_transfer(g, edge.second, old, plan.machine[w])
                         - v522_transfer(g, edge.second, p, plan.machine[w]);
                }
            }
            const Tick work = v522_work(g, v, p)-v522_work(g, v, old);
            const Tick score = diff-std::max(Tick{0}, work)
                             + (signals.critical[v] ? std::max(Tick{0}, -work) : 0);
            moves.push_back({score, signals.pos[v], p});
        }
    }
    if (stop.expired()) return {};
    std::stable_sort(moves.begin(), moves.end(), [](const auto& a, const auto& b) {
        return a.score > b.score;
    });
    return moves;
}

void order_search(SearchRun& run, Plan& plan, Clock::time_point cutoff) {
    cutoff = std::min(cutoff, run.end);
    if (run.expired(cutoff)) return;
    Plan candidate(run.g.n);
    while (!run.expired(cutoff)) {
        ++run.iterations;
        const auto moves = v522_order_catalog(run.g, plan, {cutoff});
        if (moves.empty() || run.expired(cutoff)) return;
        const auto prefix = save_prefix(run.g, plan);
        bool improved = false;
        for (const auto& move : moves) {
            if (run.expired(cutoff)) return;
            auto order = plan.order;
            std::rotate(order.begin()+move.left, order.begin()+move.right, order.begin()+move.right+1);
            const Status status = run.evaluate(candidate, order, nullptr, &prefix, move.left, eft, -1,
                                               plan.value, cutoff);
            if ((status != ok && status != pruned) || run.expired(cutoff)) return;
            if (status == ok && candidate.value < plan.value) {
                std::swap(plan, candidate);
                ++run.accepted;
                improved = true;
                break;
            }
        }
        if (!improved) return;
    }
}

void local_search(SearchRun& run, Plan& plan, Clock::time_point cutoff, bool blockers) {
    cutoff = std::min(cutoff, run.end);
    if (run.expired(cutoff)) return;
    Plan candidate(run.g.n);
    while (!run.expired(cutoff)) {
        ++run.iterations;
        const V522Stop stop{cutoff};
        V522Signals signals(run.g);
        if (!signals.prepare(run.g, plan, stop)) return;
        const auto base = v522_map_catalog(run.g, plan, signals, stop);
        if (run.expired(cutoff)) return;
        const auto prefix = save_prefix(run.g, plan);
        auto scan = [&](const std::vector<V522MapAction>& moves) -> Status {
            for (const auto& move : moves) {
                if (run.expired(cutoff)) return deadline;
                auto assignment = plan.machine;
                Index cut = signals.pos[move.u];
                assignment[move.u] = move.target;
                if (move.v >= 0) {
                    assignment[move.v] = move.other;
                    cut = std::min(cut, signals.pos[move.v]);
                }
                const Status status = run.evaluate(candidate, plan.order, &assignment, &prefix, cut,
                                                   fixed, -1, plan.value, cutoff);
                if (status != ok && status != pruned) return status;
                if (run.expired(cutoff)) return deadline;
                if (status == ok && candidate.value < plan.value) {
                    std::swap(plan, candidate);
                    ++run.accepted;
                    return ok;
                }
            }
            return pruned;
        };
        auto status = scan(base);
        if (status == pruned && blockers && !run.expired(cutoff)) {
            status = scan(v522_blocker_catalog(run.g, plan, signals, base, stop));
        }
        if (status != ok) return;
    }
}

void pin_search(SearchRun& run, Plan& plan, Clock::time_point cutoff) {
    cutoff = std::min(cutoff, run.end);
    if (run.expired(cutoff)) return;
    Plan candidate(run.g.n);
    while (!run.expired(cutoff)) {
        ++run.iterations;
        const auto moves = v522_pin_catalog(run.g, plan, {cutoff});
        if (moves.empty() || run.expired(cutoff)) return;
        const auto prefix = save_prefix(run.g, plan);
        bool improved = false;
        for (const auto& move : moves) {
            if (run.expired(cutoff)) return;
            const Status status = run.evaluate(candidate, plan.order, nullptr, &prefix, move.cut,
                                               pin_then_eft, move.processor, plan.value, cutoff);
            if ((status != ok && status != pruned) || run.expired(cutoff)) return;
            if (status == ok && candidate.value < plan.value) {
                std::swap(plan, candidate);
                ++run.accepted;
                improved = true;
                break;
            }
        }
        if (!improved) return;
    }
}

void v522_relocate(SearchRun& run, std::vector<Index>& order) {
    const auto& g = run.g;
    const Index source = run.uniform(0, g.n-1), u = order[source];
    order.erase(order.begin()+source);
    std::vector<Index> pos(g.n);
    for (Index i = 0; i < g.n-1; ++i) pos[order[i]] = i;
    Index lo = 0, hi = g.n-1;
    for (const auto& e : g.incoming[u]) lo = std::max(lo, pos[e.parent]+1);
    for (Index child : g.outgoing[u]) hi = std::min(hi, pos[child]);
    order.insert(order.begin()+run.uniform(lo, hi), u);
}

void ils_search(SearchRun& run, Plan& plan) {
    const auto ready = Clock::now();
    if (ready >= run.end) return;
    const auto span = run.end-ready;
    order_search(run, plan, ready+span/4);
    local_search(run, plan, ready+span/2, false);
    Plan candidate(run.g.n);
    for (std::uint64_t round = 0; !run.expired(); ++round) {
        auto sequence = plan.order;
        v522_relocate(run, sequence);
        if (run.expired()) return;
        v522_relocate(run, sequence);
        std::vector<Index> assignment;
        if (round%3 != 0) {
            assignment = plan.machine;
            if (round%3 == 1 && !run.g.edges.empty()) {
                const auto& edge = run.g.edges[run.uniform(0, static_cast<Index>(run.g.edges.size()-1))];
                assignment[edge.first] = assignment[edge.second] = run.uniform(0, run.g.q-1);
            } else if (round%3 == 2) {
                const Index count = std::min(run.g.n, Index{3});
                std::array<Index, 3> selected{};
                for (Index i = 0; i < count; ++i) {
                    Index u;
                    do {
                        u = run.uniform(0, run.g.n-1);
                    } while (std::find(selected.begin(), selected.begin()+i, u) != selected.begin()+i);
                    selected[i] = u;
                }
                for (Index i = 0; i < count; ++i) assignment[selected[i]] = run.uniform(0, run.g.q-1);
            }
        }
        if (run.expired()) return;
        const auto* requested = assignment.empty() ? nullptr : &assignment;
        const Status status = run.evaluate(candidate, sequence, requested, nullptr, 0,
                                           requested ? fixed : eft, -1, -1, run.end);
        if (status != ok || run.expired()) return;
        ++run.iterations;
        local_search(run, candidate, std::min(run.end, Clock::now()+std::chrono::milliseconds(12)),
                     false);
        if (candidate.value < plan.value) {
            std::swap(plan, candidate);
            ++run.accepted;
        }
    }
}

} // namespace

// Select 0=order, 1=base mapping, 2=blocker swaps, 3=pin. Returns row count,
// or invalid/failure. If capacity is too small, returns the required count
// without writing. Each row contains six signed int64 values.
DAG_EXPORT Index v522_catalog(const Prefix* prefix, Index kind, Tick* output, Index capacity) noexcept {
    return guarded([&]() -> Index {
        if (!prefix || kind < 0 || kind > 3 || capacity < 0 || (!output && capacity)) return invalid;
        const auto& g = prefix->graph;
        Plan plan(g.n);
        plan.order = prefix->order;
        plan.machine = prefix->machine;
        plan.start = prefix->start;
        plan.end = prefix->end;
        plan.value = *std::max_element(plan.end.begin(), plan.end.end());
        const V522Stop stop{Clock::time_point::max()};
        std::vector<std::array<Tick, 6>> rows;
        if (kind == 0) {
            for (const auto& move : v522_order_catalog(g, plan, stop)) {
                const auto& q = move.quality;
                rows.push_back({q[0], q[1], q[2], q[3], move.left, move.right});
            }
        } else if (kind == 3) {
            for (const auto& move : v522_pin_catalog(g, plan, stop)) {
                rows.push_back({move.score, move.cut, move.processor, -1, -1, -1});
            }
        } else {
            V522Signals signals(g);
            if (!signals.prepare(g, plan, stop)) return failure;
            auto moves = v522_map_catalog(g, plan, signals, stop);
            if (kind == 2) moves = v522_blocker_catalog(g, plan, signals, moves, stop);
            for (const auto& move : moves) {
                rows.push_back({move.score, move.u, move.v, move.target, move.other, -1});
            }
        }
        if (rows.size() > static_cast<std::size_t>(std::numeric_limits<Index>::max())) return failure;
        const auto count = static_cast<Index>(rows.size());
        if (capacity >= count && count > 0) {
            for (const auto& row : rows) {
                output = std::copy(row.begin(), row.end(), output);
            }
        }
        return count;
    });
}

namespace {
