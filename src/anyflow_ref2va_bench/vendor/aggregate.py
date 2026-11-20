"""Merge VQ / T-DINO shards, normalise, aggregate to RF / IR / VQ(auto) / VQ-G / T-DINO and write summary.json + summary.md.

Hierarchy (paper protocol): item scores -> normalised to 0-100 -> mean within checklist group -> mean over groups (sample level)
-> mean within task family -> mean over families. Overall = mean(RF, IR, VQ-auto); VQ-auto = mean of the three
range-normalised automated metrics (DOVER++ technical sigmoid, Aesthetic V2.5, UnifiedReward physics).
Only cases judged for every system are used (cross-system intersection), so content-filtered cases drop out for all systems."""
import collections
import glob
import json
import math
import os

import numpy as np

from common import HERE, load_cases

DOVER_MEAN, DOVER_STD = 0.1107, 0.07355  # official DOVER fuse constants for the technical branch
VQ_KEYS = ("dover_tech", "aesthetic", "physics")


def _merge_parts(out, sub, keys):
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for k in keys:
        for f in glob.glob(f"{out}/{sub}/parts/{k}/*.jsonl" if sub == "vq" else f"{out}/{sub}/parts/*.jsonl"):
            s = os.path.basename(f).split(".shard")[0]
            for l in open(f):
                r = json.loads(l)
                by[s][r["id"]].update({kk: v for kk, v in r.items() if kk != "id"})
    return by


def _dim_score(items, scores, lo, hi):
    groups = collections.defaultdict(list)
    for it in items:
        v = scores.get(it["id"])
        v = v.get("s") if isinstance(v, dict) else v
        if isinstance(v, (int, float)):
            groups[it["group"]].append((min(max(v, lo), hi) - lo) / (hi - lo) * 100)
    return sum(sum(g) / len(g) for g in groups.values()) / len(groups) if groups else None


def _ranges(cfg, vq):
    mode = cfg["vq_ranges"]
    if mode == "pooled":
        rng = {}
        for k in ("dover_tech_sigmoid", "aesthetic", "physics"):
            v = [r[k] for d in vq.values() for r in d.values() if r.get(k) is not None]
            rng[k] = [float(np.percentile(v, 1)), float(np.percentile(v, 99))] if v else None
        return {k: v for k, v in rng.items() if v}
    return json.load(open(f"{HERE}/vq_ranges_default.json" if mode == "default" else mode))


def aggregate(cfg):
    out = cfg["out_dir"]
    fam = {c["id"]: c["row"]["family"] for c in load_cases(cfg)}
    cl = {json.loads(l)["key"]: json.loads(l)["checklist"] for l in open(f"{out}/checklists.jsonl")}
    per = collections.defaultdict(dict)
    for l in open(f"{out}/judge.jsonl"):
        d = json.loads(l)
        if d["id"] not in fam:
            continue
        c, vq = cl[d["id"]], d.get("vq", {}).get("vq_g")
        per[d["system"]][d["id"]] = {
            "rf": _dim_score(c["rf_items"], d.get("rf", {}), 1, 5), "ir": _dim_score(c["ir_items"], d.get("ir", {}), 1, 3),
            "vqg": (vq - 1) / 4 * 100 if isinstance(vq, (int, float)) else None, "family": fam[d["id"]]}
    systems = [s for s in cfg["systems"] if s in per]
    common = sorted(set.intersection(*[set(per[s]) for s in systems]))
    for s in systems:
        per[s] = {i: per[s][i] for i in common}

    vq = _merge_parts(out, "vq", VQ_KEYS)
    for s, d in vq.items():
        os.makedirs(f"{out}/vq", exist_ok=True)
        with open(f"{out}/vq/{s}.jsonl", "w") as f:
            for i, r in sorted(d.items()):
                if r.get("dover_tech") is not None:
                    r["dover_tech_sigmoid"] = 1 / (1 + math.exp(-(r["dover_tech"] - DOVER_MEAN) / DOVER_STD))
                f.write(json.dumps({"id": i, **r}) + "\n")
    rng = _ranges(cfg, vq) if vq else {}
    json.dump(rng, open(f"{out}/vq_ranges_used.json", "w"), indent=1)
    for s in systems:
        for i, r in vq.get(s, {}).items():
            if i in per[s] and all(r.get(k) is not None for k in VQ_KEYS):
                v = [min(max((r[k] - rng[k][0]) / (rng[k][1] - rng[k][0]), 0), 1) * 100 for k in rng]
                per[s][i]["vq"] = sum(v) / len(v)
    td = _merge_parts(out, "tdino", [None])
    for s, d in td.items():
        with open(f"{out}/tdino/{s}.jsonl", "w") as f:
            for i, r in sorted(d.items()):
                f.write(json.dumps({"id": i, **r}) + "\n")
        for i, r in d.items():
            if s in per and i in per[s]:
                per[s][i]["tdino"] = r["tdino"]

    metrics = ("rf", "ir", "vq", "vqg", "tdino")
    fams = sorted({fam[i] for i in common})
    fam_idx = {f: np.array([k for k, i in enumerate(common) if fam[i] == f]) for f in fams}
    arr = {s: {m: np.array([per[s][i].get(m) if per[s][i].get(m) is not None else np.nan for i in common]) for m in metrics} for s in systems}

    def fam_mean(x, idx_by_fam):
        v = [np.nanmean(x[idx]) for idx in idx_by_fam.values() if len(idx) and not np.all(np.isnan(x[idx]))]
        return float(np.mean(v)) if v else None

    def row(a, idx_by_fam):
        m = {k: fam_mean(a[k], idx_by_fam) for k in metrics}
        m["overall"] = float(np.mean([m["rf"], m["ir"], m["vq"]])) if None not in (m["rf"], m["ir"], m["vq"]) else None
        m["overall_g"] = float(np.mean([m["rf"], m["ir"], m["vqg"]])) if None not in (m["rf"], m["ir"], m["vqg"]) else None
        return m

    summary = {s: {**row(arr[s], fam_idx), "n": len(common)} for s in systems}
    by_family = {s: {f: row(arr[s], {f: fam_idx[f]}) for f in fams} for s in systems}
    if cfg["bootstrap"]:  # paired, family-stratified bootstrap over cases (same resample for every system)
        rs, boots = np.random.RandomState(0), collections.defaultdict(list)
        for _ in range(cfg["bootstrap"]):
            idx = {f: rs.choice(v, len(v)) for f, v in fam_idx.items()}
            for s in systems:
                m = row(arr[s], idx)
                for k in ("rf", "ir", "vq", "overall"):
                    boots[(s, k)].append(m[k])
        for s in systems:
            summary[s]["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                  for k in ("rf", "ir", "vq", "overall") if None not in (v := boots[(s, k)])}
    json.dump({"prompt_version": next(json.loads(l)["version"] for l in open(f"{out}/judge.jsonl")),
               "judge_model": cfg["judge"]["model"], "systems": summary, "by_family": by_family}, open(f"{out}/summary.json", "w"), indent=1)

    f1 = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
    ci_s = lambda ci: "-" if not ci else f"{ci[0]:.1f}-{ci[1]:.1f}"  # noqa: E731
    lines = [f"n = {len(common)} cases judged for every system; judge `{cfg['judge']['model']}`", "",
             "| system | RF | IR | VQ(auto) | VQ-G | T-DINO | Overall (RF/IR/VQ) | 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for s in sorted(systems, key=lambda s: -(summary[s]["overall"] or summary[s]["overall_g"] or 0)):
        m, ci = summary[s], summary[s].get("ci95", {}).get("overall")
        lines.append(f"| {s} | {f1(m['rf'])} | {f1(m['ir'])} | {f1(m['vq'])} | {f1(m['vqg'])} | "
                     f"{f1(None if m['tdino'] is None else 100 * m['tdino'])} | {f1(m['overall'])} | {ci_s(ci)} |")
    for k, name in (("overall", "Overall"), ("rf", "RF"), ("ir", "IR"), ("vq", "VQ(auto)")):
        lines += ["", f"### {name} by task family", "", "| system | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
        lines += [f"| {s} | " + " | ".join(f1(by_family[s][f][k]) for f in fams) + " |" for s in systems]
    open(f"{out}/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:len(systems) + 4]))
