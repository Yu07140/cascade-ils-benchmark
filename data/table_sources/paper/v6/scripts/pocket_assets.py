"""Recompute manuscript diagnostics from archived certificate bounds and sealed journals."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
POCKET = ROOT/"v6_benchmark/step4_pocket_diagnostics"
EXACT = ROOT/"local-collab/data/gemini-research-20261124/evidence/results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def certificate_summary():
    recovered=read(POCKET/"real_certificates.json")
    assert sha256((ROOT/recovered["source"]).read_bytes()).hexdigest()==recovered["source_sha256"]
    real=recovered["rows"]
    synthetic={}
    for suffix in ("", "_retries"):
        for row in lines(EXACT/f"codex_g12_night_validation{suffix}.jsonl"):
            c=row["condition"]
            key=(row["group"],c["q"],c["beta"],c["ccr"])
            point={k:[row[k]["lo"],row[k]["hi"]] for k in "OSM"}
            if key in synthetic:
                previous=synthetic[key]
                assert row["H"]==previous["H"]
                point={k:[max(point[k][0],previous[k][0]),min(point[k][1],previous[k][1])] for k in "OSM"}
            synthetic[key]=dict(H=row["H"],ccr=c["ccr"],**point)
    assert all(r[k][0]==r[k][1] for r in synthetic.values() for k in "OSM")
    result=[]
    for label,cohort in (("Synthetic",list(synthetic.values())),("Application-derived",real)):
        for ccr in sorted({r["ccr"] for r in cohort}):
            rows=[r for r in cohort if r["ccr"]==ccr]
            metrics=defaultdict(list)
            for r in rows:
                h=r["H"]
                ol,ou=r["O"]
                sl,su=r["S"]
                ml,mu=r["M"]
                assert ol==ou and ol<=sl<=su<=h and ol<=ml<=mu<=h
                metrics["order"].append((100*(h-su)/h,100*(h-sl)/h))
                metrics["map"].append((100*(h-mu)/h,100*(h-ml)/h))
                metrics["joint"].append((100*(min(sl,ml)-ou)/h,100*(min(su,mu)-ol)/h))
            result.append(dict(cohort=label,ccr=ccr,n=len(rows),
                closed=sum(all(r[k][0]==r[k][1] for k in "OSM") for r in rows),
                **{key:list(map(mean,zip(*points))) for key,points in metrics.items()}))
    return result


def diagnostics():
    spec=read(POCKET/"protocol.json")
    settings=read(POCKET/"env_info.json")
    sealed={}
    sources={"measurements":"complete", "pin":"pin_complete"}
    for name,marker in sources.items():
        path=POCKET/f"{name}.jsonl"
        assert sha256(path.read_bytes()).hexdigest()==read(POCKET/f"{marker}.json")["journal_sha256"]
        sealed[name]=lines(path)
    assert len({(r["group"],r["graph"],r["ccr"],r.get("q"),r["arm"],r.get("budget"))
                for r in sealed["measurements"]})==len(sealed["measurements"])
    buckets=defaultdict(list)
    for row in sealed["measurements"]:
        buckets[row["group"]].append(row)
    assert len(buckets["static"])==240*len(spec["ccr"])*4
    assert len(buckets["e2e"])==60*len(spec["ccr"])*len(spec["budgets"])*2
    assert len(buckets["q"])==len(spec["sample"])*len(spec["q"])*len(spec["ccr"])*len(spec["budgets"])*len(spec["arms"])
    frozen=POCKET.parent/"step4_full_multistart"
    assert sha256((frozen/"protocol.json").read_bytes()).hexdigest()==spec["source_protocol_sha256"]
    for arm in ("HEFT","MPEFT","PEFT","IPPTS"):
        by_case={(r["graph"],r["ccr"]):r["value"] for r in buckets["static"] if r["arm"]==arm}
        archived={(r["graph"],r["ccr"]):r["start"] for r in lines(frozen/f"scalar_{arm}.jsonl")}
        assert by_case==archived,arm
    rng=np.random.default_rng(spec["bootstrap"]["seed"])
    def saving(r):
        return 100*(r["heft"]-r["value"])/r["heft"]
    def summarize(group, reference):
        pairing=index(group)
        ref=index(reference)
        assert pairing.keys()==ref.keys()
        blocks=defaultdict(list)
        for k,row in pairing.items():
            assert row["heft"]==ref[k]["heft"]
            blocks[row["graph"]].append(saving(row)-saving(ref[k]))
        values=np.array([mean(v) for k,v in sorted(blocks.items())])
        draws=rng.choice(values,size=(spec["bootstrap"]["draws"],len(values))).mean(axis=1)
        return dict(saving=mean(map(saving,group)),delta=float(values.mean()),ci=np.quantile(draws,[.025,.975]).tolist(),
                    evaluated=median(r["evaluated"] for r in group),timeouts=sum(r["timeout"] for r in group),
                    late_starts=sum(r.get("initial_late",False) for r in group))
    def index(rows):
        return {(r["graph"],r["ccr"]):r for r in rows}
    times=[]
    for arm in ("HEFT","MPEFT","PEFT","IPPTS"):
        ms=[r["ms"] for r in buckets["static"] if r["arm"]==arm]
        times.append(dict(arm=arm,n=len(ms),median=median(ms),p95=float(np.quantile(ms,.95)),maximum=max(ms)))
    q_rows=[]
    e2e=[]
    for budget in spec["budgets"]:
        for q in spec["q"]:
            groups={arm:[r for r in buckets["q"] if (r["arm"],r["q"],r["budget"])==(arm,q,budget)]
                    for arm in spec["arms"]}
            for arm,group in groups.items():
                q_rows.append(dict(q=q,budget=budget,arm=arm,**summarize(group,groups["Matched-ILS"])))
        groups={arm:[r for r in buckets["e2e"] if (r["arm"],r["budget"])==(arm,budget)] for arm in ("HEFT","MPEFT")}
        assert not any(r["initial_late"] for group in groups.values() for r in group)
        e2e.append(dict(budget=budget,heft=summarize(groups["HEFT"],groups["HEFT"]),
                        mpeft=summarize(groups["MPEFT"],groups["HEFT"])))
    pin=[]
    for matched in sorted({r["match_family"] for r in sealed["pin"]}):
        for ccr in spec["ccr"]:
            for family in ("cycles",matched):
                cohort=[r for r in sealed["pin"] if (r["match_family"],r["ccr"],r["family"])==(matched,ccr,family)]
                assert cohort and len(index(cohort))==len(cohort)
                n=sum(r["attempted"] for r in cohort)
                accepted=sum(r["accepted"] for r in cohort)
                full=sum(r["complete"] for r in cohort)
                pin.append(dict(matched=matched,ccr=ccr,family=family,n=len(cohort),attempted=n,accepted=accepted,
                    rate=100*accepted/n if n else None,changes=sum(r["changes"] for r in cohort)/accepted if accepted else None,
                    complete=full,complete_changes=sum(r["complete_changes"] for r in cohort)/full if full else None,
                    timeouts=sum(r["timeout"] for r in cohort),min_tasks=min(r["tasks"] for r in cohort),
                    max_tasks=max(r["tasks"] for r in cohort)))
    return dict(spec=spec,hardware=settings,static=times,q=q_rows,e2e=e2e,pin=pin,
                calls={**{key:len(rows) for key,rows in buckets.items()},"pin":len(sealed["pin"])})
