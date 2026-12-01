#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _WIN32
#define DAG_EXPORT extern "C" __declspec(dllexport)
#else
#define DAG_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
using Tick = std::int64_t;
using Index = std::int32_t;
using Clock = std::chrono::steady_clock;
constexpr Tick max_tick = std::numeric_limits<Tick>::max();

enum Status : Index { ok = 0, pruned = 1, deadline = 2, invalid = -1, failure = -2 };
enum Mode { eft, fixed, pin_then_eft, mixed };

struct Edge {
    Index parent;
    std::size_t cost_offset;
};

struct Slot {
    Tick start, end;
    Index position;
};

struct Instance {
    Index n, q;
    Tick step_bound;
    std::vector<Tick> work, transfer;
    std::vector<std::vector<Edge>> incoming;
    std::vector<std::vector<Index>> outgoing;
    std::vector<std::pair<Index,Index>> edges;
    std::vector<Tick> rank;
    std::vector<double> edge_mean;
    bool scalar = true;
};

struct Prefix {
    const Instance& graph;
    std::vector<Index> order, machine;
    std::vector<Tick> start, end;
    std::vector<std::vector<Slot>> calendar;
};

struct Output {
    Index* order;
    Index* machine;
    Tick* start;
    Tick* end;
    Tick value;
};

struct TimeLimit {
    Clock::time_point start = Clock::now();
    Tick duration;
    bool expired() const {
        return duration >= 0 && Clock::now() - start >= std::chrono::nanoseconds(duration);
    }
};

Tick earliest_slot(const std::vector<Slot>& slots, Tick ready, Tick work) {
    auto it = std::upper_bound(slots.begin(), slots.end(), ready,
                               [](Tick t, const Slot& slot) { return t < slot.start; });
    if (it != slots.begin()) {
        ready = std::max(ready, (it-1)->end);
    }
    for (; it != slots.end() && ready + work > it->start; ++it) {
        ready = std::max(ready, it->end);
    }
    return ready + work;
}

void add_slot(std::vector<Slot>& slots, Slot slot) {
    auto place = std::lower_bound(slots.begin(), slots.end(), slot.start,
                                  [](const Slot& a, Tick t) { return a.start < t; });
    slots.insert(place, slot);
}

Status replay(const Instance& g, const Index* order, const Index* requested, Index cut,
              const Prefix* prefix, Mode mode, Index pin, const Tick* tail, Tick ceiling,
              const TimeLimit& limit, Output& out, const double* penalty=nullptr,
              double score_tolerance=0) {
    if (limit.expired()) return deadline;
    if (cut < 0 || cut > g.n || (cut && !prefix)) return invalid;
    std::vector<std::vector<Slot>> calendars(g.q);
    std::fill_n(out.end, g.n, Tick{0});
    if (prefix) {
        for (Index i = 0; i < cut; ++i) {
            Index u = prefix->order[i];
            if (order[i] != u || (requested && requested[u] != prefix->machine[u])) return invalid;
            out.machine[u] = prefix->machine[u];
            out.start[u] = prefix->start[u];
            out.end[u] = prefix->end[u];
        }
        for (Index p = 0; p < g.q; ++p) {
            const auto& saved = prefix->calendar[p];
            calendars[p].reserve(saved.size());
            std::copy_if(saved.begin(), saved.end(), std::back_inserter(calendars[p]),
                         [cut](Slot s) { return s.position < cut; });
        }
    }
    std::vector<Tick> ready(g.q);
    std::vector<Tick> finish(g.q);
    for (Index i = cut; i < g.n; ++i) {
        if ((i-cut)%16 == 0 && limit.expired()) return deadline;
        Index u = order[i];
        if (u < 0 || u >= g.n || out.end[u] != 0) return invalid;
        const bool pinned = mode == fixed || (mode == mixed && requested[u] >= 0);
        Index low = pinned ? requested[u] : (mode == pin_then_eft && i == cut ? pin : 0);
        if (low < 0 || low >= g.q) return invalid;
        Index high = pinned || (mode == pin_then_eft && i == cut) ? low+1 : g.q;
        std::fill(ready.begin()+low, ready.begin()+high, Tick{0});
        for (const Edge& e : g.incoming[u]) {
            Tick end = out.end[e.parent];
            if (!end) return invalid;
            const Tick* row = g.transfer.data()+e.cost_offset+
                              static_cast<std::size_t>(out.machine[e.parent])*g.q;
            for (Index p = low; p < high; ++p) {
                ready[p] = std::max(ready[p], end+row[p]);
            }
        }
        Tick best = max_tick;
        Index target = low;
        double min_score = std::numeric_limits<double>::infinity();
        for (Index p = low; p < high; ++p) {
            Tick end = earliest_slot(calendars[p], ready[p],
                                     g.work[static_cast<std::size_t>(u)*g.q+p]);
            finish[p] = end;
            if (penalty) min_score = std::min(min_score,
                static_cast<double>(end)+penalty[static_cast<std::size_t>(u)*g.q+p]);
            else if (end < best) {
                best = end;
                target = p;
            }
        }
        if (penalty) {
            for (Index p = low; p < high; ++p) {
                double score = static_cast<double>(finish[p])+penalty[static_cast<std::size_t>(u)*g.q+p];
                if (score <= min_score+score_tolerance*std::max(1.0,std::abs(min_score))
                    && finish[p] < best) {
                    best = finish[p];
                    target = p;
                }
            }
        }
        if (ceiling >= 0 && (best >= ceiling || (tail && tail[u] >= ceiling-best))) return pruned;
        Tick start = best-g.work[static_cast<std::size_t>(u)*g.q+target];
        out.machine[u] = target;
        out.start[u] = start;
        out.end[u] = best;
        add_slot(calendars[target], Slot{start, best, i});
    }
    std::copy_n(order, g.n, out.order);
    out.value = *std::max_element(out.end, out.end+g.n);
    return ok;
}

template<class F> Index guarded(F call) noexcept {
    try { return call(); }
    catch (...) { return failure; }
}

// Order statistics over task IDs support the same CTS as a sorted ready list.
class ReadySet {
    std::vector<Index> tree;
public:
    Index count = 0;
    explicit ReadySet(Index n) : tree(static_cast<std::size_t>(n)+1, 0) {}
    void add(Index u, Index delta) {
        count += delta;
        for (auto i = static_cast<std::size_t>(u)+1; i < tree.size(); i += i & (~i+1)) {
            tree[i] += delta;
        }
    }
    Index at(Index rank) const {
        std::size_t bit = 1, pos = 0;
        while (bit <= (tree.size()-1)/2) bit *= 2;
        for (; bit; bit /= 2) {
            auto next = pos+bit;
            if (next < tree.size() && tree[next] <= rank) {
                rank -= tree[next];
                pos = next;
            }
        }
        return static_cast<Index>(pos);
    }
};

Index choose(double gene, Index size) {
    if (!std::isfinite(gene) || gene < 0 || gene >= 1 || size <= 0) return -1;
    return static_cast<Index>(gene*size);
}
} // namespace

DAG_EXPORT void* create_instance(Index n, Index q, Index m, const Index* endpoints,
                                  const Tick* work, const Tick* transfer) noexcept {
    try {
        if (n < 1 || q < 1 || m < 0) return nullptr;
        auto width = static_cast<std::size_t>(q)*q;
        auto work_count = static_cast<std::size_t>(n)*q;
        auto transfer_count = static_cast<std::size_t>(m)*width;
        auto max_work = *std::max_element(work, work+work_count);
        auto max_transfer = m ? *std::max_element(transfer, transfer+transfer_count) : 0;
        if (*std::min_element(work, work+work_count) <= 0 ||
            (m && *std::min_element(transfer, transfer+transfer_count) < 0) ||
            max_work >= max_tick/n || max_transfer >= max_tick/n-max_work) return nullptr;
        auto graph = std::make_unique<Instance>();
        graph->n = n;
        graph->q = q;
        graph->step_bound = max_work + max_transfer;
        graph->work.assign(work, work+work_count);
        if (m) graph->transfer.assign(transfer, transfer+transfer_count);
        graph->incoming.resize(n);
        graph->outgoing.resize(n);
        for (Index e = 0; e < m; ++e) {
            auto i = static_cast<std::size_t>(e)*2;
            Index u = endpoints[i], v = endpoints[i+1];
            if (u < 0 || v >= n || u >= v) return nullptr;
            graph->incoming[v].push_back(Edge{u, static_cast<std::size_t>(e)*width});
            graph->outgoing[u].push_back(v);
            graph->edges.emplace_back(u,v);
            double sum = 0;
            auto edge_start=static_cast<std::size_t>(e)*width;
            for (Index p=0; p<q; ++p) for (Index r=0; r<q; ++r) {
                Tick cost=transfer[edge_start+static_cast<std::size_t>(p)*q+r];
                if (p!=r) {
                    sum += static_cast<double>(cost);
                    if (cost!=transfer[edge_start+1]) graph->scalar=false;
                } else if (cost!=0) graph->scalar=false;
            }
            graph->edge_mean.push_back(q>1 ? sum/static_cast<double>(q*(q-1.0)) : 0.0);
        }
        // Objective ticks are int64; the scaled rank also needs room for q(q-1).
        const Tick rank_bound = (static_cast<Tick>(n))*graph->step_bound;
        if (q>1 && rank_bound > max_tick/q/(q-1)) return nullptr;
        graph->rank.assign(n,0);
        std::vector<Tick> tail_rank(n,0);
        for (Index v=n; v-- >0;) {
            Tick total=0;
            for (Index p=0; p<q; ++p) total += work[static_cast<std::size_t>(v)*q+p];
            graph->rank[v] = (q-1)*total+tail_rank[v];
            for (const Edge& e : graph->incoming[v]) {
                Tick sum = std::accumulate(transfer+e.cost_offset,
                                           transfer+e.cost_offset+width,Tick{0});
                tail_rank[e.parent]=std::max(tail_rank[e.parent],graph->rank[v]+sum);
            }
        }
        return graph.release();
    } catch (...) { return nullptr; }
}

DAG_EXPORT void destroy_instance(Instance* graph) noexcept { delete graph; }

DAG_EXPORT void* create_prefix(const Instance* graph, const Index* order, const Index* machine,
                              const Tick* start, const Tick* end) noexcept {
    try {
        const Index n = graph->n;
        auto prefix = std::make_unique<Prefix>(Prefix{*graph, {order, order+n}, {machine, machine+n},
                                                     {start, start+n}, {end, end+n}, {}});
        prefix->calendar.resize(graph->q);
        std::vector<bool> seen(n, false);
        for (Index i = 0; i < n; ++i) {
            Index u = order[i];
            if (u < 0 || u >= n || seen[u] || machine[u] < 0 || machine[u] >= graph->q ||
                start[u] < 0 || end[u] <= start[u] ||
                end[u] > (static_cast<Tick>(i)+1)*graph->step_bound ||
                end[u]-start[u] != graph->work[static_cast<std::size_t>(u)*graph->q+machine[u]]) {
                return nullptr;
            }
            for (const Edge& e : graph->incoming[u]) {
                if (!seen[e.parent]) return nullptr;
                auto offset = e.cost_offset+
                              static_cast<std::size_t>(machine[e.parent])*graph->q+machine[u];
                if (start[u] < end[e.parent] || start[u]-end[e.parent] < graph->transfer[offset]) {
                    return nullptr;
                }
            }
            seen[u] = true;
            prefix->calendar[machine[u]].push_back(Slot{start[u], end[u], i});
        }
        for (auto& slots : prefix->calendar) {
            std::sort(slots.begin(), slots.end(), [](Slot a, Slot b) { return a.start < b.start; });
            for (std::size_t j = 1; j < slots.size(); ++j) {
                if (slots[j-1].end > slots[j].start) return nullptr;
            }
        }
        return prefix.release();
    } catch (...) { return nullptr; }
}

DAG_EXPORT void destroy_prefix(Prefix* prefix) noexcept { delete prefix; }

DAG_EXPORT Index decode_eft_full(const Instance* graph, const Index* order, Tick ns,
                                 Output* out) noexcept {
    return guarded([&] { return replay(*graph, order, nullptr, 0, nullptr, eft, -1,
                                       nullptr, -1, TimeLimit{Clock::now(), ns}, *out); });
}

DAG_EXPORT Index decode_fixed_assign_full(const Instance* graph, const Index* order,
                                          const Index* machine, Tick ns, Output* out) noexcept {
    return guarded([&] { return replay(*graph, order, machine, 0, nullptr, fixed, -1,
                                       nullptr, -1, TimeLimit{Clock::now(), ns}, *out); });
}

DAG_EXPORT Index eval_order_candidate(const Prefix* prefix, const Index* order, Index cut,
                                      Index fixed_map, const Tick* tail, Tick ceiling, Tick ns,
                                      Output* out) noexcept {
    return guarded([&] {
        return replay(prefix->graph, order, fixed_map ? prefix->machine.data() : nullptr,
                      cut, prefix, fixed_map ? fixed : eft, -1, tail, ceiling,
                      TimeLimit{Clock::now(), ns}, *out);
    });
}

DAG_EXPORT Index eval_assign_candidate(const Prefix* prefix, const Index* group, const Index* target,
                                       Index count, Index cascade, const Tick* tail, Tick ceiling,
                                       Tick ns, Output* out) noexcept {
    return guarded([&]() -> Index {
        TimeLimit limit{Clock::now(), ns};
        if (limit.expired()) return deadline;
        auto& g = prefix->graph;
        if (count < 1 || count > g.n || (cascade && count != 1)) return invalid;
        std::vector<Index> machine = prefix->machine;
        std::vector<bool> changed(g.n, false);
        for (Index j = 0; j < count; ++j) {
            if (group[j] < 0 || group[j] >= g.n || changed[group[j]] ||
                target[j] < 0 || target[j] >= g.q) return invalid;
            changed[group[j]] = true;
            machine[group[j]] = target[j];
        }
        Index cut = 0;
        while (!changed[prefix->order[cut]]) ++cut;
        return replay(g, prefix->order.data(), cascade ? nullptr : machine.data(), cut, prefix,
                      cascade ? pin_then_eft : fixed, target[0], tail, ceiling, limit, *out);
    });
}

DAG_EXPORT Index rrega_decode_and_eval(const Instance* graph, const double* chrom, Tick ns,
                                      Output* out) noexcept {
    return guarded([&]() -> Index {
        TimeLimit limit{Clock::now(), ns};
        if (limit.expired()) return deadline;
        const Index n = graph->n, q = graph->q;
        std::vector<Index> order(n), machine(n), degree(n);
        ReadySet ready(n);
        for (Index v = 0; v < n; ++v) {
            degree[v] = static_cast<Index>(graph->incoming[v].size());
            if (!degree[v]) ready.add(v, 1);
        }
        for (Index i = 0; i < n; ++i) {
            if (i%16 == 0 && limit.expired()) return deadline;
            Index rank = choose(chrom[i], ready.count);
            Index p = choose(chrom[static_cast<std::size_t>(n)+i], q);
            if (rank < 0 || rank >= ready.count || p < 0 || p >= q) return invalid;
            Index u = ready.at(rank);
            ready.add(u, -1);
            order[i] = u;
            machine[u] = p;
            for (Index v : graph->outgoing[u]) {
                if (--degree[v] == 0) ready.add(v, 1);
            }
        }
        return replay(*graph, order.data(), machine.data(), 0, nullptr, fixed, -1,
                      nullptr, -1, limit, *out);
    });
}

// Step 2.2 runs complete search loops inside a single C ABI call.
namespace {
struct Plan {
    std::vector<Index> order, machine;
    std::vector<Tick> start, end;
    Tick value = 0;

    explicit Plan(Index n) : order(n), machine(n), start(n), end(n) {}
    Output output() { return {order.data(),machine.data(),start.data(),end.data(),0}; }
};

Tick elapsed_ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

Tick time_left(Clock::time_point start, Clock::time_point stop) {
    return std::max<Tick>(0,std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count());
}

Prefix save_prefix(const Instance& g,const Plan& plan) {
    std::vector<std::vector<Slot>> calendars(g.q);
    for (Index i=0; i<g.n; ++i) {
        Index u=plan.order[i];
        calendars[plan.machine[u]].push_back({plan.start[u],plan.end[u],i});
    }
    for (auto& calendar : calendars) {
        std::sort(calendar.begin(),calendar.end(),[](Slot a, Slot b){ return a.start<b.start; });
    }
    return Prefix{g,plan.order,plan.machine,plan.start,plan.end,std::move(calendars)};
}

std::vector<Index> positions(const Plan& p) {
    std::vector<Index> result(p.order.size());
    for (std::size_t i=0; i<p.order.size(); ++i) result[p.order[i]]=static_cast<Index>(i);
    return result;
}

Tick transfer_cost(const Instance& g,Index u,Index v,Index p,Index r) {
    for (const Edge& e:g.incoming[v]) {
        if (e.parent==u) return g.transfer[e.cost_offset+static_cast<std::size_t>(p)*g.q+r];
    }
    throw std::invalid_argument("communication requested for a non-edge");
}

struct SearchRun {
    const Instance& g;
    Clock::time_point end;
    std::mt19937_64 rng;
    std::uint64_t evaluated=0,accepted=0,iterations=0;
    Tick eval_ns=0;
    std::vector<Tick> tail;

    SearchRun(const Instance& graph,Clock::time_point stop,std::uint64_t seed)
        : g(graph),end(stop),rng(seed),tail(g.n,0) {
        for (Index v=g.n; v-- >0;) {
            auto row=g.work.begin()+static_cast<std::size_t>(v)*g.q;
            Tick lower=*std::min_element(row,row+g.q)+tail[v];
            for (const Edge& e:g.incoming[v]) tail[e.parent]=std::max(tail[e.parent],lower);
        }
    }

    bool expired() const { return Clock::now()>=end; }
    bool expired(Clock::time_point cutoff) const { return Clock::now()>=std::min(end,cutoff); }
    Index uniform(Index lo,Index hi) { return std::uniform_int_distribution<Index>(lo,hi)(rng); }
    double random() { return std::generate_canonical<double,53>(rng); }

    Status evaluate(Plan& dst,const std::vector<Index>& order,
                    const std::vector<Index>* assignment=nullptr,const Prefix* prefix=nullptr,
                    Index cut=0,Mode mode=eft,Index pin=-1,Tick ceiling=-1,
                    Clock::time_point cutoff=Clock::time_point::max()) {
        auto begin=Clock::now();
        auto limit=TimeLimit{begin,time_left(begin,std::min(end,cutoff))};
        auto out=dst.output();
        Status result=replay(g,order.data(),assignment ? assignment->data():nullptr,
                             cut,prefix,mode,pin,ceiling<0 ? nullptr:tail.data(),ceiling,limit,out);
        eval_ns+=elapsed_ns(begin);
        if (result==ok || result==pruned) ++evaluated;
        if (result==ok) dst.value=out.value;
        if (result==invalid || result==failure) throw std::runtime_error("invalid search proposal");
        return result;
    }

    Status chromosome(Plan& dst,const std::vector<double>& chrom,
                      Clock::time_point cutoff=Clock::time_point::max()) {
        auto begin=Clock::now();
        auto out=dst.output();
        auto result=static_cast<Status>(rrega_decode_and_eval(&g,chrom.data(),
            time_left(begin,std::min(end,cutoff)),&out));
        eval_ns+=elapsed_ns(begin);
        if (result==ok) {
            ++evaluated;
            dst.value=out.value;
        }
        if (result==invalid || result==failure) throw std::runtime_error("invalid RREGA chromosome");
        return result;
    }
};

std::vector<Index> ranked_ready_order(const Instance& g,const std::vector<double>& rank) {
    auto compare=[&](Index u,Index v){ return rank[u]==rank[v] ? u>v:rank[u]<rank[v]; };
    std::priority_queue<Index,std::vector<Index>,decltype(compare)> ready(compare);
    std::vector<Index> degree(g.n),order;
    order.reserve(g.n);
    for (Index u=0; u<g.n; ++u) {
        degree[u]=static_cast<Index>(g.incoming[u].size());
        if (degree[u]==0) ready.push(u);
    }
    while (!ready.empty()) {
        Index u=ready.top();
        ready.pop();
        order.push_back(u);
        for (Index v:g.outgoing[u]) if (--degree[v]==0) ready.push(v);
    }
    return order;
}

Plan construct_heft(const Instance& g) {
    Plan plan(g.n);
    std::vector<Index> order(g.n);
    std::iota(order.begin(),order.end(),Index{0});
    std::sort(order.begin(),order.end(),[&](Index u,Index v) {
        return g.rank[u]==g.rank[v] ? u<v:g.rank[u]>g.rank[v];
    });
    auto out=plan.output();
    if (replay(g,order.data(),nullptr,0,nullptr,eft,-1,nullptr,-1,
               TimeLimit{Clock::now(),-1},out)!=ok) throw std::logic_error("HEFT replay");
    plan.value=out.value;
    return plan;
}

Plan construct_mpeft(const Instance& g) {
    const std::size_t words=(static_cast<std::size_t>(g.n)+63)/64;
    std::vector<std::vector<std::uint64_t>> desc(g.n,std::vector<std::uint64_t>(words,0));
    std::vector<double> dct(g.n),rank(g.n),comm(g.n,0),denominator(g.n,0);
    std::vector<double> oct(g.work.size(),0),penalty(g.work.size(),0);
    std::vector<Index> cps(g.work.size(),-1);
    for (Index v=g.n; v-- >0;) {
        auto row=static_cast<std::size_t>(v)*g.q;
        dct[v]=comm[v]+static_cast<double>(*std::min_element(g.work.begin()+row,
                                                             g.work.begin()+row+g.q));
        rank[v]=dct[v];
        if (g.outgoing[v].size()>static_cast<std::size_t>(g.q)+1) {
            for (Index u:g.outgoing[v]) denominator[v]+=rank[u];
            denominator[v]+=comm[v];
        }
        for (Index u=0; u<g.n; ++u) {
            if (desc[v][u/64] & (std::uint64_t{1}<<(u%64))) rank[v]+=dct[u];
        }
        double optimistic=std::numeric_limits<double>::infinity();
        for (Index r=0; r<g.q; ++r) {
            optimistic=std::min(optimistic,oct[row+r]+static_cast<double>(g.work[row+r]));
            double weight=denominator[v]>0 ? rank[cps[row+r]]/denominator[v] : 1;
            penalty[row+r]=oct[row+r]*weight;
        }
        for (const Edge& e:g.incoming[v]) {
            Index u=e.parent;
            auto parent=static_cast<std::size_t>(u)*g.q;
            double c=g.edge_mean[e.cost_offset/(static_cast<std::size_t>(g.q)*g.q)];
            comm[u]+=c;
            for (std::size_t word=0; word<words; ++word) desc[u][word]|=desc[v][word];
            desc[u][v/64]|=std::uint64_t{1}<<(v%64);
            for (Index p=0; p<g.q; ++p) {
                double candidate=std::min(oct[row+p]+static_cast<double>(g.work[row+p]),optimistic+c);
                if (candidate>oct[parent+p] ||
                    (candidate==oct[parent+p] && (cps[parent+p]<0 || v<cps[parent+p]))) {
                    oct[parent+p]=candidate;
                    cps[parent+p]=v;
                }
            }
        }
    }
    Plan plan(g.n);
    auto order=ranked_ready_order(g,rank);
    auto out=plan.output();
    if (replay(g,order.data(),nullptr,0,nullptr,eft,-1,nullptr,-1,
               TimeLimit{Clock::now(),-1},out,penalty.data())!=ok) throw std::logic_error("MPEFT replay");
    plan.value=out.value;
    return plan;
}

Plan construct_predictive(const Instance& g,bool ippts) {
    if (!g.scalar) throw std::invalid_argument("predictive native path requires scalar communication");
    std::vector<double> matrix(g.work.size(),0),penalty(g.work.size(),0),rank(g.n,0);
    std::vector<double> row(g.q);
    for (Index u=g.n; u-- >0;) {
        auto from=static_cast<std::size_t>(u)*g.q;
        if (ippts && g.outgoing[u].empty()) {
            for (Index p=0;p<g.q;++p) matrix[from+p]=static_cast<double>(g.work[from+p]);
        }
        for (Index v:g.outgoing[u]) {
            auto to=static_cast<std::size_t>(v)*g.q;
            for (Index p=0;p<g.q;++p) row[p]=matrix[to+p]+static_cast<double>(g.work[to+p])+
                                                    (ippts ? static_cast<double>(g.work[from+p]):0);
            Tick comm=g.q>1 ? transfer_cost(g,u,v,0,1):0;
            double best=*std::min_element(row.begin(),row.end())+static_cast<double>(comm);
            for (Index p=0;p<g.q;++p) matrix[from+p]=std::max(matrix[from+p],std::min(row[p],best));
        }
        for (Index p=0;p<g.q;++p) {
            rank[u]+=matrix[from+p];
            penalty[from+p]=matrix[from+p]-(ippts ? static_cast<double>(g.work[from+p]):0);
        }
        rank[u]=std::nearbyint(rank[u]/g.q*1e6)*1e-6;
        if (ippts) rank[u]*=static_cast<double>(g.outgoing[u].size());
    }
    Plan plan(g.n);
    auto order=ranked_ready_order(g,rank);
    auto out=plan.output();
    if (replay(g,order.data(),nullptr,0,nullptr,eft,-1,nullptr,-1,
               TimeLimit{Clock::now(),-1},out,penalty.data(),1e-12)!=ok) {
        throw std::logic_error("predictive replay");
    }
    plan.value=out.value;
    return plan;
}

#include "v522_search.inc"
#include "ga_search.inc"
#include "neighborhood_search.inc"
#include "neighborhood_v623.inc"
#include "cascade_ils_v623.inc"

struct TournamentStats {
    std::uint64_t evaluated, accepted, iterations;
    Tick wall_ns, init_ns, eval_ns;
};

void copy_plan(const Plan& plan,Output& out) {
    std::copy(plan.order.begin(),plan.order.end(),out.order);
    std::copy(plan.machine.begin(),plan.machine.end(),out.machine);
    std::copy(plan.start.begin(),plan.start.end(),out.start);
    std::copy(plan.end.begin(),plan.end.end(),out.end);
    out.value=plan.value;
}
} // namespace

DAG_EXPORT Index tournament_solve(const Instance* graph,Index arm,std::uint64_t seed,
                                  Tick ns,Output* winner,Output* heft,TournamentStats* stats) noexcept {
    return guarded([&]() -> Index {
        auto begin=Clock::now();
        auto stop=begin+std::chrono::nanoseconds(ns);
        auto base=construct_heft(*graph);
        auto plan=base;
        auto init=elapsed_ns(begin);
        SearchRun run(*graph,stop,seed);
        switch (arm) {
            case 0: break;
            case 1: plan=construct_mpeft(*graph); break;
            case 2: ils_search(run,plan); break;
            case 3: vns_search(run,plan); break;
            case 4: lns_search(run,plan); break;
            case 5: mpqga_search(run,plan); break;
            case 6: rrega_search(run,plan); break;
            case 7: order_search(run,plan,stop); break;
            case 8: local_search(run,plan,stop,true); break;
            case 9: pin_search(run,plan,stop); break;
            case 10: {
                auto ready=Clock::now();
                auto middle=ready+(stop-ready)/2;
                order_search(run,plan,middle);
                local_search(run,plan,stop,true);
                break;
            }
            case 11: plan=construct_predictive(*graph,false); break;
            case 12: plan=construct_predictive(*graph,true); break;
            case 13: vns_v623(run,plan); break;
            case 14: lns_v623(run,plan); break;
            case 15: mpqga_v623(run,plan); break;
            case 16: cascade_ils_v623(run,plan,false); break;
            case 17: cascade_ils_v623(run,plan,true); break;
            default: return invalid;
        }
        copy_plan(plan,*winner);
        copy_plan(base,*heft);
        *stats={run.evaluated,run.accepted,run.iterations,elapsed_ns(begin),init,run.eval_ns};
        return ok;
    });
}

#include "multistart.inc"
