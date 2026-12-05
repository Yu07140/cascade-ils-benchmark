"""Build the offline Step 3.1 report from the audited development journal."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

import numpy as np


HERE = Path(__file__).resolve().parent
FOCUS = "v6-CascadeILS"
REFERENCES = ("Matched-ILS", "MPQGA", "TwoStage-50/50", "v6-OrderLocalILS")
SIZE_EDGES = (150, 400, 800, 1200)
SIZE_LABELS = ("<150", "150–399", "400–799", "800–1199", "≥1200")
TRAITS = ("longest_chain", "max_layer_width")
STRATA = {
    "all": "全部", "real": "真实", "synthetic": "合成", "ccr_0.5": "CCR 0.5",
    "ccr_5": "CCR 5", "large": "≥800 任务", "small": "<800 任务",
    "real_ccr_0.5": "真实 · CCR 0.5", "real_ccr_5": "真实 · CCR 5",
    "synthetic_ccr_0.5": "合成 · CCR 0.5", "synthetic_ccr_5": "合成 · CCR 5",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def call_key(call):
    return call["arm"], call["budget_ms"]


def topology_count(frames):
    return len({frame["graph"] for frame in frames})


def read_snapshot(run_dir, segments):
    protocol_bytes = (run_dir / "protocol.json").read_bytes()
    audit_bytes = (run_dir / "audit.json").read_bytes()
    protocol, audit = json.loads(protocol_bytes), json.loads(audit_bytes)
    rows = {row["id"]: row for row in protocol["rows"]}
    require(rows and len(rows) == len(protocol["rows"]), "empty or duplicate protocol graph IDs")
    require(all(r["pool"] == "dev_pool" and r["kind"] in ("real", "synthetic")
                and 0 < r["tasks"] <= r["n"] for r in rows.values()), "invalid development manifest")
    ccrs, budgets = protocol["ccr"], protocol["budgets_ms"]
    require(sorted(ccrs) == [0.5, 5] and sorted(budgets) == [100, 500], "unexpected CCR or budgets")
    ctors, arms = protocol["constructors"], protocol["iterative"]
    require(set(ctors) == {"HEFT", "PEFT", "IPPTS", "MPEFT"} and len(ctors) == 4
            and len(arms) == len(set(arms)) == 8, "expected four constructors and eight iterative arms")
    expected = {(arm, None) for arm in ctors} | {(arm, b) for arm in arms for b in budgets}
    frames, inputs, statuses, timeouts = {}, set(), Counter(), Counter()
    journal_hash, file_info = hashlib.sha256(), []
    for path in segments:
        segment_hash = hashlib.sha256()
        durations = []
        with path.open("rb") as stream:
            for line_no, line in enumerate(stream, 1):
                journal_hash.update(line)
                segment_hash.update(line)
                require(line.endswith(b"\n"), f"uncommitted tail in {path.name}:{line_no}")
                frame = json.loads(line)
                graph, ccr = frame["graph"], frame["ccr"]
                key = graph, ccr
                require(graph in rows and ccr in ccrs and key not in frames, f"invalid or duplicate input {key}")
                row = rows[graph]
                require(all(frame[k] == row[k] for k in ("kind", "family", "tasks")), f"metadata mismatch {key}")
                if "seed_index" in row:
                    require(frame["seed"] == protocol["cost_seed"] + 1000 * row["seed_index"] + ccrs.index(ccr),
                            f"seed mismatch {key}")
                fingerprint = frame["input_sha256"]
                require(isinstance(fingerprint, str) and len(fingerprint) == 64 and fingerprint not in inputs,
                        f"invalid or duplicate input hash {key}")
                inputs.add(fingerprint)
                calls = {call_key(call): call for call in frame["calls"]}
                require(calls.keys() == expected and len(frame["calls"]) == len(expected), f"arm grid mismatch {key}")
                heft = calls["HEFT", None]
                require(heft["status"] == "ok" and heft["value"] == frame["heft"], f"HEFT mismatch {key}")
                for lane, call in calls.items():
                    status = call["status"]
                    require(call["audit"] is True and status in ("ok", "hard_timeout")
                            and type(call["value"]) is int and call["value"] > 0
                            and type(call["evaluated"]) is int and call["evaluated"] >= 0
                            and nonnegative(call["wall_ms"]), f"invalid scored call {key} {lane}")
                    statuses[status] += 1
                    if status == "hard_timeout":
                        require(call["value"] == heft["value"] and call["schedule"] == heft["schedule"],
                                f"invalid hard-timeout fallback {key} {lane}")
                        timeouts[lane] += 1
                require(nonnegative(frame["elapsed_seconds"]), f"invalid frame wall time {key}")
                durations.append(frame["elapsed_seconds"])
                frame["calls"] = calls
                frames[key] = frame
        file_info.append(dict(file=path.name, sha256=segment_hash.hexdigest(),
                              frames=len(durations), elapsed_seconds=math.fsum(durations)))
    missing = {(graph, ccr) for graph in rows for ccr in ccrs} - frames.keys()
    require(not missing, f"journal incomplete: {len(missing)} missing frame(s), e.g. {sorted(missing)[:3]}")
    require(audit["audited"] == sum(statuses.values()) and audit["inputs"] == len(frames)
            and audit["hard_timeouts"] == timeouts.total(), "independent audit totals disagree with journal")
    if "replay_status" in audit:
        require(audit["replay_status"] == "all passed", "independent replay did not pass")
    if "outcome_counts" in audit:
        require(Counter(audit["outcome_counts"]) == statuses, "audited status counts disagree with journal")
    if "hard_timeouts_by_arm" in audit:
        logged = {(r["arm"], r["budget_ms"]): r["count"] for r in audit["hard_timeouts_by_arm"]}
        require(Counter(logged) == timeouts, "audited timeout lanes disagree with journal")
    if "calls_sha256" in audit:
        require(audit["calls_sha256"] == journal_hash.hexdigest(), "audit hash differs from concatenated journals")
    frame_seconds = math.fsum(f["elapsed_seconds"] for f in frames.values())
    lane_seconds = math.fsum(c["wall_ms"] for f in frames.values() for c in f["calls"].values()) / 1000
    for field, value in (("sum_instance_wall_seconds", frame_seconds), ("sum_lane_wall_seconds", lane_seconds)):
        if field in audit:
            require(math.isclose(audit[field], value, rel_tol=1e-8, abs_tol=1e-6), f"audit {field} differs")
    source = dict(protocol_sha256=sha256(protocol_bytes), audit_sha256=sha256(audit_bytes),
                  journals=file_info, calls_sha256=journal_hash.hexdigest(), audit=audit,
                  elapsed_seconds=frame_seconds, lane_seconds=lane_seconds, outcomes=dict(statuses))
    return protocol, rows, [frames[key] for key in sorted(frames)], source


def merge_traits(rows, protocol, catalog):
    selected = rows
    digest = None
    if catalog is not None:
        data = catalog.read_bytes()
        digest = sha256(data)
        require(protocol.get("catalog_sha256", digest) == digest, "catalog hash differs from frozen protocol")
        selected = {}
        for entry in json.loads(data)["rows"]:
            graph = entry["id"]
            if graph in rows:
                require(graph not in selected and all(entry[key] == rows[graph][key]
                        for key in ("kind", "family", "tasks", "pool")), f"catalog metadata mismatch {graph}")
                selected[graph] = entry
        require(selected.keys() == rows.keys(), "catalog missing development protocol IDs")
    ratios = {g: {f"{t}_fraction": row[t] / row["tasks"] for t in TRAITS if t in row}
              for g, row in selected.items()}
    cuts = {}
    for trait in TRAITS:
        name = f"{trait}_fraction"
        values = [r[name] for r in ratios.values() if name in r]
        if values:
            cuts[name] = np.quantile(values, [0.25, 0.5, 0.75]).tolist()
    return ratios, cuts, digest


def bins(tasks):
    return SIZE_LABELS[sum(tasks >= edge for edge in SIZE_EDGES)]


def task_band(tasks):
    if tasks < 200:
        return "<200 任务"
    return "200–799 任务" if tasks < 800 else "≥800 任务"


def groups(frames):
    result = {key: [] for key in STRATA}
    for frame in frames:
        kind, ccr = frame["kind"], frame["ccr"]
        for key in ("all", kind, f"ccr_{ccr:g}", f"{kind}_ccr_{ccr:g}",
                    "large" if frame["tasks"] >= 800 else "small"):
            result[key].append(frame)
    return result


def midranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[ordered[stop]] == values[ordered[start]]:
            stop += 1
        for index in ordered[start:stop]:
            ranks[index] = (start + 1 + stop) / 2
        start = stop
    return ranks


def signed_rank(delta):
    # Rounded percentage-point differences suppress floating-point near ties.
    differences = [x for value in delta if (x := round(value, 12)) != 0]
    if not differences:
        return dict(statistic=0.0, p=1.0, nonzero=0)
    ranks = [int(2 * rank) for rank in midranks(list(map(abs, differences)))]
    positive = sum(rank for rank, d in zip(ranks, differences) if d > 0)
    tail = min(positive, sum(ranks) - positive)
    # Distribution of the sum of signed positive ranks under independent fair signs.
    # The lower tail only needs cells through the observed statistic.
    probabilities = np.zeros(tail + 1)
    probabilities[0] = 1.0
    for rank in ranks:
        probabilities *= 0.5
        if rank <= tail:
            probabilities[rank:] += probabilities[:-rank]
    return dict(statistic=tail / 2, p=min(1.0, 2 * float(probabilities.sum())), nonzero=len(ranks))


def clustered_means(values):
    blocks = defaultdict(list)
    for graph, value in values:
        blocks[graph].append(value)
    return blocks


def interval(blocks, draws, rng):
    if len(blocks) < 2:
        return None
    sums = np.array([math.fsum(b) for b in blocks.values()])
    counts = np.array([len(b) for b in blocks.values()])
    samples = []
    for start in range(0, draws, 512):
        pick = rng.integers(0, len(blocks), size=(min(512, draws - start), len(blocks)))
        samples.extend(sums[pick].sum(axis=1) / counts[pick].sum(axis=1))
    return np.quantile(samples, [0.025, 0.975]).tolist()


def weighted_median(values, weights):
    ordered = sorted(zip(values, weights))
    half = math.fsum(weights) / 2
    cumulative = 0.0
    for index, (value, weight) in enumerate(ordered):
        cumulative += weight
        if math.isclose(cumulative, half, rel_tol=1e-12):
            return (value + ordered[index + 1][0]) / 2
        if cumulative > half:
            return value


def arm_table(frames, arms, budget, family_equal=False):
    by_family = defaultdict(list)
    ranks = {a: [] for a in arms}
    for frame in frames:
        by_family[frame["family"]].append(frame)
        values = [frame["calls"][a, budget]["value"] for a in arms]
        for arm, rank in zip(arms, midranks(values)):
            ranks[arm].append(rank)
    weights = [len(frames) / (len(by_family) * len(by_family[f["family"]]))
               for f in frames] if family_equal else [1.0] * len(frames)

    def average(values):
        return math.fsum(value * weight for value, weight in zip(values, weights)) / len(frames)

    result = {}
    for arm in arms:
        calls = [f["calls"][arm, budget] for f in frames]
        ratios = [c["value"] / f["heft"] for f, c in zip(frames, calls)]
        result[arm] = dict(mean_ratio=average(ratios), savings_pct=average([100 * (1 - r) for r in ratios]),
                           median_ratio=weighted_median(ratios, weights), mean_rank=average(ranks[arm]),
                           evaluated_median=weighted_median([c["evaluated"] for c in calls], weights),
                           hard_timeouts=sum(c["status"] == "hard_timeout" for c in calls)) if frames else None
    return result


def describe_rows(cases):
    losses = [-c["delta_pp"] for c in cases if c["result"] == "loss"]
    wins = sum(c["result"] == "win" for c in cases)
    n = len(cases)
    return dict(n=n, topologies=topology_count(cases), wins=wins, ties=n-wins-len(losses), losses=len(losses),
                loss_rate=len(losses) / n if n else None, median_loss_pp=median(losses) if losses else None,
                mean_delta_pp=mean(c["delta_pp"] for c in cases) if n else None)


def paired_cases(frames, focus, ref, budget, traits, cuts):
    output = []
    for f in frames:
        left, right = (f["calls"][arm, budget] for arm in (focus, ref))
        delta = right["value"] - left["value"]
        graph = f["graph"]
        features = traits[graph]
        quartiles = {t: 1 + sum(features[t] > cut for cut in edges) for t, edges in cuts.items() if t in features}
        output.append(dict(graph=graph, kind=f["kind"], family=f["family"], tasks=f["tasks"], ccr=f["ccr"],
                           size=bins(f["tasks"]), heft=f["heft"], focus_value=left["value"], ref_value=right["value"],
                           focus_status=left["status"], ref_status=right["status"],
                           delta_pp=100 * delta / f["heft"], result="win" if delta > 0 else "loss" if delta < 0 else "tie",
                           trait_fractions=features, trait_quartiles=quartiles))
    return output


def comparison(cases, draws, rng):
    result = describe_rows(cases)
    blocks = clustered_means((c["graph"], c["delta_pp"]) for c in cases)
    result.update(ci95_pp=interval(blocks, draws, rng),
                  wilcoxon_instance=signed_rank([c["delta_pp"] for c in cases]) if cases else None,
                  wilcoxon_topology=signed_rank([mean(b) for b in blocks.values()]) if cases else None)
    return result


def partition(records, key):
    result = defaultdict(list)
    for record in records:
        result[key(record)].append(record)
    return dict(sorted(result.items()))


def analysis(protocol, frames, source, traits, cuts, focus, refs, draws, seed):
    rng = np.random.default_rng(seed)
    strata = groups(frames)
    families = partition(strata["real"], lambda f: f["family"])
    types = partition(strata["synthetic"], lambda f: f["family"])
    sizes = {size: [f for f in frames if bins(f["tasks"]) == size] for size in SIZE_LABELS}
    bands = {label: [f for f in frames if task_band(f["tasks"]) == label]
             for label in ("<200 任务", "200–799 任务", "≥800 任务")}
    summary = dict(source=source, focus=focus, references=refs, q=protocol["q"], cost_seed=protocol["cost_seed"],
                   dll_sha256=protocol["dll_sha256"], bootstrap=dict(draws=draws, seed=seed), trait_cut_points=cuts,
                   counts={key: dict(instances=len(g), topologies=topology_count(g)) for key, g in strata.items()},
                   real_family_counts={key: dict(instances=len(g), topologies=topology_count(g)) for key, g in families.items()},
                   synthetic_type_counts={key: dict(instances=len(g), topologies=topology_count(g)) for key, g in types.items()},
                   constructors={key: arm_table(g, protocol["constructors"], None) for key, g in strata.items()},
                   budgets={})
    case_export = {}
    for budget in protocol["budgets_ms"]:
        arms = protocol["iterative"]
        def tables(groups):
            return {key: dict(instances=len(g), topologies=topology_count(g), arms=arm_table(g, arms, budget))
                    for key, g in groups.items()}

        entry = dict(strata=tables(strata), synthetic_types=tables(types), sizes=tables(sizes),
                     task_bands=tables(bands),
                     real_family_equal=arm_table(strata["real"], arms, budget, family_equal=True), pairs={})
        summary["budgets"][str(budget)] = entry
        case_export[str(budget)] = {}
        for ref in refs:
            cases = paired_cases(frames, focus, ref, budget, traits, cuts)
            by_stratum = groups(cases)
            real_cases = partition(by_stratum["real"], lambda c: c["family"])
            family_stats = {key: describe_rows(g) for key, g in real_cases.items()}
            family_values = {family: [stat["mean_delta_pp"]] for family, stat in family_stats.items()}
            means = [v[0] for v in family_values.values()]
            signs = [round(v, 12) for v in means]
            family_equal = dict(mean_delta_pp=mean(means) if means else None, ci95_pp=interval(family_values, draws, rng),
                                positive=sum(d > 0 for d in signs), flat=sum(d == 0 for d in signs),
                                negative=sum(d < 0 for d in signs), families=family_stats)
            condition_groups = {
                "family": partition(cases, lambda c: f"{c['kind']}/{c['family']}"),
                "size": {s: [c for c in cases if c["size"] == s] for s in SIZE_LABELS},
                "requested_size": partition(cases, lambda c: task_band(c["tasks"])),
                "ccr": partition(cases, lambda c: f"{c['ccr']:g}"),
                "kind": partition(cases, lambda c: c["kind"]),
            }
            for trait in cuts:
                condition_groups[trait] = {f"Q{i}": [c for c in cases if c["trait_quartiles"].get(trait) == i]
                                           for i in range(1, 5)}
                condition_groups[trait]["missing"] = [c for c in cases if trait not in c["trait_quartiles"]]
            condition_stats = {feature: {label: describe_rows(g) for label, g in sections.items()}
                               for feature, sections in condition_groups.items()}
            type_stats={key:describe_rows(g) for key,g in
                        partition(by_stratum["synthetic"],lambda c:c["family"]).items()}
            type_signs=[round(item["mean_delta_pp"],12) for item in type_stats.values()]
            synthetic_direction=dict(types=type_stats,positive=sum(d>0 for d in type_signs),
                                     flat=sum(d==0 for d in type_signs),negative=sum(d<0 for d in type_signs))
            entry["pairs"][ref] = dict(strata={k: comparison(g, draws, rng) for k, g in by_stratum.items()},
                                       real_family_equal=family_equal, synthetic_direction=synthetic_direction,
                                       loss_conditions=condition_stats)
            case_export[str(budget)][ref] = cases
    return summary, case_export


def formatted(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def signed(value):
    return "—" if value is None else f"{value:+.3f}"


def ci_text(ci):
    return "—" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def p_text(test):
    return "—" if test is None else f"{test['p']:.3g}"


def wtl(record):
    return f"{record['wins']}/{record['ties']}/{record['losses']}"


def md_table(lines, headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in cells) + " |"

    lines.extend([line(headers), line(["---"] * len(headers))])
    lines.extend(line(row) for row in rows)
    lines.append("")


def metrics(record):
    if record is None:
        return "—"
    return f"{record['savings_pct']:.3f} / {record['mean_rank']:.2f} / {record['evaluated_median']:g}"


def loss_cells(stat):
    rate = "—" if stat["loss_rate"] is None else f"{stat['loss_rate']:.1%}"
    return f"{stat['losses']}/{stat['n']} ({rate}) · {formatted(stat['median_loss_pp'])}"


def report(summary, protocol, run_dir):
    source = summary["source"]
    audit = source["audit"]
    focus = summary["focus"]
    refs = summary["references"]
    counts = summary["counts"]
    arms = protocol["iterative"]
    lines = ["# Step 3.1 开发集调度基准", "", "## 摘要", "",
             f"共 {counts['all']['topologies']} 张开发拓扑、{counts['all']['instances']} 个 CCR 实例。"
             f"真实图 {counts['real']['topologies']} 张、{len(summary['real_family_counts'])} 个家族，"
             f"合成图 {counts['synthetic']['topologies']} 张、{len(summary['synthetic_type_counts'])} 种结构。"
             f"独立重放 {audit['audited']:,} 次，硬超时 {audit['hard_timeouts']} 次，均按 HEFT 回退计分。", ""]
    for budget, entry in summary["budgets"].items():
        g = entry["strata"]["all"]["arms"]
        leader = max(arms, key=lambda arm: g[arm]["savings_pct"])
        pair = entry["pairs"][refs[0]]["strata"]["all"]
        lines += [f"- {budget} ms 全部实例等权时，{leader} 平均节省最多（{g[leader]['savings_pct']:.3f}%）。"
                  f"{focus} 相对 {refs[0]} 的平均配对差为 {signed(pair['mean_delta_pp'])} pp，"
                  f"拓扑 bootstrap 95% 区间 {ci_text(pair['ci95_pp'])}，胜/平/负 {wtl(pair)}。"]
    lines += ["", "## 样本与运行核对", "",
              f"处理器数 {summary['q']}，成本种子 `{summary['cost_seed']}`，DLL SHA-256 `{summary['dll_sha256']}`。",
              "", f"已提交实例墙钟之和 {source['elapsed_seconds']:.3f} 秒（{source['elapsed_seconds']/60:.2f} 分钟），"
              f"其中各计分调用墙钟之和 {source['lane_seconds']:.3f} 秒。实例总时长由逐帧求和，排除段间停顿与未提交实例。"]
    if audit.get("independent_replay_wall_seconds") is not None:
        lines += [f"计时结束后，独立重放耗时 {audit['independent_replay_wall_seconds']:.3f} 秒。"]
    if audit.get("commit_file_span_seconds") is not None:
        lines += [f"审计记录的日志文件时间跨度为 {audit['commit_file_span_seconds']:.3f} 秒，可包含暂停。"]
    lines.append("")
    md_table(lines, ("日志段", "已提交实例", "实例墙钟之和（秒）"),
             [(s["file"], s["frames"], formatted(s["elapsed_seconds"])) for s in source["journals"]])
    md_table(lines, ("方法", "预算", "硬超时"),
             [(arm, "单次构造", stat["hard_timeouts"])
              for arm,stat in summary["constructors"]["all"].items()] +
             [(arm, f"{b} ms", stat["hard_timeouts"])
              for b,entry in summary["budgets"].items()
              for arm,stat in entry["strata"]["all"]["arms"].items()])
    md_table(lines, ("种类", "家族／结构", "拓扑数", "实例数"),
             [(kind, name, g["topologies"], g["instances"])
              for kind, key in (("真实", "real_family_counts"), ("合成", "synthetic_type_counts"))
              for name, g in summary[key].items()])
    lines += ["## 构造器工期比", "", "每格为实例等权平均工期比 / 中位工期比，分母为同一实例的 HEFT 工期。比值越小越好。", ""]
    md_table(lines, ("样本组", "实例数", *protocol["constructors"]),
             [(title, counts[key]["instances"], *(
                 f"{g['mean_ratio']:.4f} / {g['median_ratio']:.4f}" if g else "—"
                 for g in summary["constructors"][key].values())) for key, title in STRATA.items()])
    save_values = [abs(a["savings_pct"]) for entry in summary["budgets"].values()
                   for g in entry["sizes"].values() for a in g["arms"].values() if a]
    scale = max(0.1, math.ceil(max(save_values, default=0) * 10 / 16) / 10)
    for budget, entry in summary["budgets"].items():
        lines += [f"## {budget} ms 迭代方法", "",
                  "每格依次为平均 HEFT 节省（%）、并列平均名次、候选评估次数中位数。"
                  "名次按同一实例八臂工期排序，并列取平均名次。真实家族等权给予每个家族相同总权重，适用于三项指标。", ""]
        primary = [(STRATA[key], g["instances"], g["arms"]) for key, g in entry["strata"].items()]
        primary.insert(2, ("真实 · 家族等权", counts["real"]["instances"], entry["real_family_equal"]))
        primary.extend((key, g["instances"], g["arms"]) for key, g in entry["synthetic_types"].items())
        md_table(lines, ("样本组", "实例数", *arms),
                 [(label, n, *(metrics(g[a]) for a in arms)) for label, n, g in primary])
        md_table(lines, ("预设任务规模", "实例数", *arms),
                 [(label, g["instances"], *(metrics(g["arms"][a]) for a in arms))
                  for label,g in entry["task_bands"].items()])
        lines += ["### 任务规模", "",
                  f"跨预算共用刻度，每格 `█` 约为 {scale:g} 个 HEFT 工期百分点。`+` 表示节省，`−` 表示工期增加。", ""]
        size_rows = []
        for size, g in entry["sizes"].items():
            for arm in arms:
                a = g["arms"][arm]
                if not a:
                    continue
                savings = a["savings_pct"]
                bar = ("+" if savings > 0 else "−" if savings < 0 else "") + "█" * round(abs(savings) / scale)
                size_rows.append((size, g["instances"], arm, metrics(a), f"`{bar}`" if bar else "—"))
        md_table(lines, ("任务区间", "实例数", "方法", "节省 / 名次 / 评估", "节省条"), size_rows)
        lines += [f"### {focus} 的配对结果", "",
                  "正差表示焦点方法工期更短。胜平负直接比较整数工期。实例和拓扑列均为双侧 Wilcoxon 名义 p 值。", ""]
        md_table(lines, ("对照", "样本组", "实例/拓扑", "平均差（pp）", "拓扑 95% 区间", "胜/平/负", "实例 p", "拓扑均值 p"),
                 [(ref, STRATA[key], f"{stat['n']}/{stat['topologies']}", signed(stat["mean_delta_pp"]),
                   ci_text(stat["ci95_pp"]), wtl(stat), p_text(stat["wilcoxon_instance"]), p_text(stat["wilcoxon_topology"]))
                  for ref, pair in entry["pairs"].items() for key, stat in pair["strata"].items()])
        lines += ["### 真实家族同向性", ""]
        md_table(lines, ("对照", "家族等权差（pp）", "家族 bootstrap 95% 区间", "家族正/平/负"),
                 [(ref, signed(g["mean_delta_pp"]), ci_text(g["ci95_pp"]), f"{g['positive']}/{g['flat']}/{g['negative']}")
                  for ref, p in entry["pairs"].items() for g in [p["real_family_equal"]]])
        lines += ["各家族每格为实例配对平均差（pp）及胜/平/负。", ""]
        md_table(lines, ("真实家族", "实例数", *refs),
                 [(family, g["instances"], *(
                     signed(s["mean_delta_pp"]) + " · " + wtl(s)
                     for ref in refs for s in [entry["pairs"][ref]["real_family_equal"]["families"][family]]))
                  for family, g in summary["real_family_counts"].items()])
        type_result = entry["pairs"][refs[0]]["synthetic_direction"]
        lines += ["### 合成结构同向性", "",
                  f"{focus} 相对 {refs[0]} 的合成结构均值正/平/负为 "
                  f"{type_result['positive']}/{type_result['flat']}/{type_result['negative']}。", ""]
        md_table(lines, ("合成结构", "实例数", "平均差（pp）", "胜/平/负"),
                 [(key, stat["n"],signed(stat["mean_delta_pp"]),wtl(stat))
                  for key,stat in type_result["types"].items()])
        lines += ["### 失利条件", "",
                  "每格为负场数/实例数（负场率）及负场的中位工期损失（pp，正值表示损失幅度）。", ""]
        labels = {"family": "真实家族／合成结构", "size": "任务数", "requested_size": "预设规模",
                  "ccr": "CCR", "kind": "来源",
                  "longest_chain_fraction": "最长链 / 任务数", "max_layer_width_fraction": "最大层宽 / 任务数"}
        baseline = entry["pairs"][refs[0]]["loss_conditions"]
        md_table(lines, ("条件", "分组", *refs),
                 [(labels[feature], name, *(loss_cells(entry["pairs"][ref]["loss_conditions"][feature][name]) for ref in refs))
                  for feature, g in baseline.items() for name in g])
    telemetry_path = run_dir / "telemetry" / "replay" / "summary.json"
    if telemetry_path.is_file():
        telemetry = json.loads(telemetry_path.read_bytes())
        require(telemetry["official_dll_sha256"] == summary["dll_sha256"],
                "telemetry uses a different scoring DLL")
        lines += ["## 钉机下降阶段遥测", "",
                  f"单独重放 {telemetry['cases']} 个开发实例上的 {telemetry['lanes']} 次 CascadeILS 调用。"
                  "正式失利全部纳入，正式胜场按预算、CCR、来源和规模在可配对层内抽样。"
                  "保留正式胜负标签，遥测分数未回填主榜。", ""]
        rows = [r for r in telemetry["strata"] if r["ccr"] is None and r["kind"] == r["size"] == "all"
                and r["score_class"] in ("loss","win")]
        md_table(lines, ("预算", "正式胜负", "重放次数", "钉机墙钟占比", "完成候选", "接受率"),
                 [(f"{r['budget_ms']} ms", "负场" if r["score_class"]=="loss" else "胜场", r["measured"],
                   f"{r['pin_wall_share']:.2%}", f"{r['completed']:,}", f"{r['acceptance_rate']:.2%}")
                  for r in rows])
        migrated = sum(r["count"] for r in telemetry["class_migration"] if r["official"]!=r["replay"])
        lines += [
            f"重放时有 {migrated} 次的相对胜负标签发生变化。两档正式负场汇总的钉机占比均低于抽样胜场，"
            "候选接受率均高于抽样胜场。阶段耗时或接受率的单项阈值不足以解释这些失利。"
            "接受率按完成候选计，包含被安全剪枝的候选，且接受指工作解改善。"
            "阶段统计仅计钉机下降，两个 v6 臂都保留的钉机扰动未计入。",
            "",
        ]
    lines += ["## 统计口径与复现", "",
              "- 配对差为 `100 × (对照工期 − 焦点方法工期) / 同实例 HEFT 工期`。超时按已核验的 HEFT 回退值计入。",
              f"- 95% 区间来自 {summary['bootstrap']['draws']:,} 次百分位 bootstrap（种子 `{summary['bootstrap']['seed']}`）。"
              "实例等权区间以拓扑为单位有放回抽样，同一拓扑的在组 CCR 实例一起进入重采样。"
              "家族等权区间对真实家族均值做有放回抽样。仅有一个重采样单位时省略区间。",
              "- 双侧符号秩检验先将百分点差保留 12 位小数，去零，绝对差并列取平均秩，再由正负号零分布计算双侧尾概率。"
              "全平时约定 p = 1。p 值是探索性的名义值，未做多重校正。实例检验把同拓扑的 CCR 当作独立观测，"
              "因此另报告先求每个拓扑的组内均值再检验的敏感性结果。同一家族中的相关性仍可能存在。"
              " [SciPy 符号秩检验说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)",
              "- 结构分位点在正式拓扑上计算一次，每图等权，两预算和全部对照复用相同切点。等于分位点的值划入下侧组，"
              "因此并列可使某些四分位组人数少或为空。失利分层用于描述关联。"]
    for feature, cutoffs in summary["trait_cut_points"].items():
        lines += [f"- `{feature}` 的 Q1/Q2/Q3 切点为 " + " / ".join(f"{cut:.6f}" for cut in cutoffs) + "。"]
    if not summary["trait_cut_points"]:
        lines += ["- 输入缺少可用的结构目录元数据，无法计算最长链和最大层宽四分位分层。"]
    lines += ["", "[冻结协议](protocol.json) · [独立审计](audit.json) · [结构化统计](stats_summary.json) · "
              "[逐实例比较与失利明细](stats_cases.json)"]
    if (run_dir / "telemetry" / "replay" / "REPORT.md").is_file():
        lines += ["", "[钉机阶段遥测结果](telemetry/replay/REPORT.md)"]
    elif (run_dir / "telemetry" / "REPORT.md").is_file():
        lines += ["", "[钉机阶段遥测方案](telemetry/REPORT.md)"]
    return "\n".join(lines) + "\n"


def atomic_text(path, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=HERE, help="directory with protocol.json and audit.json")
    parser.add_argument("--calls", type=Path, action="append", help="relative to run dir or absolute; repeat in audit hash order")
    parser.add_argument("--catalog", type=Path, help="optional topology metadata catalog; never opens graph files")
    parser.add_argument("--focus", default=FOCUS)
    parser.add_argument("--refs", nargs=4, default=REFERENCES, metavar="ARM")
    parser.add_argument("--draws", type=int, help="override bootstrap draws in the protocol")
    parser.add_argument("--seed", type=int, help="override bootstrap seed in the protocol")
    args = parser.parse_args()
    try:
        run_dir = args.run_dir.resolve()
        paths = [run_dir / p for p in (args.calls or [Path("calls.jsonl")])]
        protocol, rows, frames, source = read_snapshot(run_dir, paths)
        require(len(set(args.refs)) == 4 and args.focus not in args.refs and
                {args.focus, *args.refs} <= set(protocol["iterative"]), "focus and four distinct references must be iterative arms")
        boot = protocol.get("bootstrap", {})
        draws = args.draws if args.draws is not None else boot.get("draws", 10000)
        seed = args.seed if args.seed is not None else boot.get("seed", 7318020261129)
        require(draws > 0 and seed >= 0, "bootstrap draws must be positive and seed nonnegative")
        catalog = args.catalog
        if catalog is None and "catalog_sha256" in protocol:
            catalog = HERE.parent / "manifest" / "dag_catalog.json"
        traits, cuts, source["catalog_sha256"] = merge_traits(rows, protocol, catalog)
        summary, cases = analysis(protocol, frames, source, traits, cuts, args.focus, args.refs, draws, seed)
        if run_dir == HERE:
            require(summary["counts"]["real"] == {"instances": 240, "topologies": 120}
                    and summary["counts"]["synthetic"] == {"instances": 120, "topologies": 60}
                    and len(summary["real_family_counts"]) == 21 and len(summary["synthetic_type_counts"]) == 6,
                    "incorrect Step 3.1 official cohort")
        outputs = {
            "stats_summary.json": json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            "stats_cases.json": json.dumps(cases, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            "REPORT.md": report(summary, protocol, run_dir),
        }
        for filename, content in outputs.items():
            atomic_text(run_dir / filename, content)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"stats_report: {exc}\n")
    print(f"Wrote REPORT.md, stats_summary.json and stats_cases.json ({len(frames)} instances)")


if __name__ == "__main__":
    main()
