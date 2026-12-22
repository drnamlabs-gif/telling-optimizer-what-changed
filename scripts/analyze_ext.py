# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Statistics for the flow-shop and VRP testbeds. Error of a run = offline error (mean over its
# 20 post-change environments of mean best-since-change minus ref) as a percentage of the mean ref over those environments, where ref is the lower of
# the iterated-greedy reference and the best value any run found in that environment.
# Usage: python analyze_ext.py flow|vrp
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon

prob = sys.argv[1]
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
runs = [json.load(open(f)) for f in glob.glob(os.path.join(R, f"runs_{prob}", "*.json"))]
ref = {int(k): np.array(v) for k, v in json.load(open(os.path.join(R, f"{prob}_ref.json"))).items()}
for o in runs:
    s = o["seed"]
    ref[s] = np.minimum(ref[s], o["env_min_best"])
key = lambda o: (o["model"].replace(":", "-") if o["arm"] not in ("none", "immig", "hyper") else "none", o["fid"], o["arm"])
E = {}
for o in runs:
    r = ref[o["seed"]]
    E.setdefault(key(o), {})[o["seed"]] = float(100 * np.mean(np.array(o["env_mean_best"][1:]) - r[1:]) / np.mean(r[1:]))

LBL = {"none": "no response", "immig": "random immigrants", "hyper": "hypermutation", "llm_nofo": "L0 no report",
       "llm": "L1 text report", "llm_placebo": "P1 placebo report", "llm_randids": "P2 scrambled targets",
       "table": "V0 table", "vlm": "V1 chart", "vlm_placebo": "Vp placebo chart", "vlm_nolabel": "A1 chart, no labels",
       "vlm_wronglabel": "A2 chart, decoy labels", "vlm_blank": "A3 blank chart"}
base = {"none": E.get(("none", "exact", "none"), {}), "hyper": E.get(("none", "exact", "hyper"), {})}
lines, stats = [], {}
order = sorted(E, key=lambda k: (k[0] != "none", k[0], k[1], list(LBL).index(k[2])))
for k in order:
    d = E[k]
    v = np.array(list(d.values()))
    row = {"n": len(v), "mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0}
    for b, bd in base.items():
        s = sorted(set(d) & set(bd))
        if len(s) >= 5 and k != ("none", "exact", b):
            x, y = np.array([d[i] for i in s]), np.array([bd[i] for i in s])
            p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
            row[f"vs_{b}"] = {"n": len(s), "rel": float(100 * (x.mean() / y.mean() - 1)),
                              "wins": int((x < y).sum()), "p": float(p)}
    stats["|".join(k)] = row
    txt = f"{k[0]:11s} {k[1]:7s} {LBL[k[2]]:24s} n={row['n']:2d} err={row['mean']:6.2f}+-{row['se']:.2f}"
    for b in ("none", "hyper"):
        if f"vs_{b}" in row:
            c = row[f"vs_{b}"]
            txt += f" | vs {b}: {c['rel']:+6.1f}% wins {c['wins']}/{c['n']} p={c['p']:.1e}"
    lines.append(txt)


# ------------------------------------------------------------ action audit (12B, exact report)
def changed(ev, kinds):
    return {i for e in ev for i in e.get("items", []) if e["kind"] in kinds}


SCHED = json.load(open(os.path.join(R, f"schedules_{prob}.json")))
S = lambda s: SCHED[str(s)]
audit = {}
for o in runs:
    if o["model"] != "gemma3:12b" or o["fid"] != "exact" or o["arm"] in ("none", "immig", "hyper"):
        continue
    sch = S(o["seed"])
    a = audit.setdefault(o["arm"], {"tp": 0, "chosen": 0, "changed": 0, "wrongdir": 0, "dir_n": 0,
                                    "imm": [], "boost": [], "calls": 0, "secs": []})
    for l in o["logs"]:
        ev = sch[l["k"]]["events"]
        act = l["action"]
        ch = changed(ev, ("escalated", "cancelled", "deprioritised", "new", "demand"))
        tgt = set(act.get("front", [])) | set(act.get("back", [])) | set(act.get("reinsert", []))
        a["tp"] += len(tgt & ch); a["chosen"] += len(tgt); a["changed"] += len(ch)
        if prob == "flow":
            up, down = changed(ev, ("escalated",)), changed(ev, ("cancelled", "deprioritised"))
            fr, bk = set(act["front"]), set(act["back"])
            a["dir_n"] += len((fr | bk) & (up | down))
            a["wrongdir"] += len(fr & down) + len(bk & up)
        a["imm"].append(act["immigrants"]); a["boost"].append(act["boost"]); a["calls"] += 1
        a["secs"].append(l.get("secs", 0))
lines.append("\naction audit (12B, exact): recall precision wrong-direction immigrants boost secs/call")
for arm, a in audit.items():
    rec = a["tp"] / max(1, a["changed"]); pre = a["tp"] / max(1, a["chosen"])
    wd = a["wrongdir"] / max(1, a["dir_n"])
    a2 = {"recall": rec, "precision": pre, "wrongdir": wd, "dir_n": a["dir_n"], "immigrants": float(np.mean(a["imm"])),
          "boost": float(np.mean(a["boost"])), "secs": float(np.mean(a["secs"])), "calls": a["calls"]}
    stats["audit|" + arm] = a2
    lines.append(f"{LBL[arm]:24s} rec={rec:.2f} prec={pre:.2f} wrongdir={wd:.2f} (n={a['dir_n']}) "
                 f"imm={a2['immigrants']:.2f} boost={a2['boost']:.1f} secs={a2['secs']:.1f}")
open(os.path.join(R, f"summary_{prob}.txt"), "w").write("\n".join(lines) + "\n")
json.dump(stats, open(os.path.join(R, f"stats_{prob}.json"), "w"), indent=1)
print("\n".join(lines))
