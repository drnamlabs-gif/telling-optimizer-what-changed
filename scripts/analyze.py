# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Tables, paired statistics and figures for the agent-assisted DOP paper.
# Reads data/runs/*.json; writes data/summary.txt, data/stats.json and figures/fig_*.pdf/png.
import glob, json, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.monospace": ["Courier New", "DejaVu Sans Mono"]})

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "data")
PAP = os.path.join(HERE, "..", "figures")
sys.path.insert(0, HERE)

R = defaultdict(dict)        # (model, fid, arm) -> seed -> run
for fn in glob.glob(os.path.join(RES, "runs", "*.json")):
    o = json.load(open(fn))
    R[(o.get("model", "none"), o.get("fid", "exact"), o["arm"])][o["seed"]] = o
CHEAP = ["none", "immig", "hyper"]


def key(arm, model="gemma3:12b", fid="exact"):
    return ("none", "exact", arm) if arm in CHEAP else (model, fid, arm)


def score(o):                 # mean error over the 20 post-change environments
    return float(np.mean(o["env_err"][1:]))


def scores(arm, **kw):
    d = R.get(key(arm, **kw), {})
    return {s: score(o) for s, o in d.items()}


def worst(arm, **kw):
    d = R.get(key(arm, **kw), {})
    return {s: float(np.max(o["env_err"][1:])) for s, o in d.items()}


def paired(a, b, **kw):
    """a vs b on common seeds (run level) and on common environments (change level)."""
    ka, kb = key(a, **kw.get("ka", {})), key(b, **kw.get("kb", {}))
    da, db = R.get(ka, {}), R.get(kb, {})
    S = sorted(set(da) & set(db))
    if len(S) < 2:
        return None
    x = np.array([score(da[s]) for s in S]); y = np.array([score(db[s]) for s in S])
    ex = np.concatenate([da[s]["env_err"][1:] for s in S]); ey = np.concatenate([db[s]["env_err"][1:] for s in S])
    return {"n_runs": len(S), "mean_a": x.mean(), "mean_b": y.mean(), "diff": (x - y).mean(),
            "rel": (x - y).mean() / y.mean(), "a_better_runs": int((x < y).sum()),
            "p_runs": float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0,
            "n_env": len(ex), "a_better_env": int((ex < ey).sum()),
            "p_env": float(wilcoxon(ex, ey).pvalue) if np.any(ex != ey) else 1.0}


LABEL = {"none": "No response", "immig": "Random immigrants", "hyper": "Hypermutation",
         "llm_nofo": "L0: LLM, no report", "llm": "L1: LLM, text report", "llm_placebo": "P1: LLM, other report",
         "llm_randids": "P2: LLM, ids scrambled", "table": "V0: table", "vlm": "V1: chart",
         "vlm_placebo": "Vp: other chart",
         "vlm_nolabel": "A1: chart, no id labels", "vlm_wronglabel": "A2: chart, decoy id labels",
         "vlm_blank": "A3: blank chart"}
MAIN = ["none", "immig", "hyper", "llm_nofo", "llm_placebo", "llm_randids", "vlm_placebo",
        "llm", "table", "vlm"]

lines, stats = [], {}
def P(s=""):
    lines.append(s); print(s)

# ---------------------------------------------------------------- Table 1
P("TABLE 1: gemma3:12b, exact reports. Error = mean over 20 post-change environments of (opt - best since change).")
P(f"{'arm':28s} {'n':>3s} {'mean':>7s} {'sd':>6s} {'median':>7s} {'worst env (mean)':>17s}")
tab1 = {}
for a in MAIN:
    sc = scores(a); w = worst(a)
    if not sc:
        continue
    v = np.array(list(sc.values())); wv = np.array(list(w.values()))
    tab1[a] = {"n": len(v), "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else 0, "median": np.median(v),
               "worst": wv.mean()}
    P(f"{LABEL[a]:28s} {len(v):3d} {v.mean():7.1f} {tab1[a]['sd']:6.1f} {np.median(v):7.1f} {wv.mean():17.1f}")
stats["table1"] = tab1

# ---------------------------------------------------------------- comparisons
P("\nPAIRED COMPARISONS (a vs b; negative diff = a better). Wilcoxon over runs and over environments.")
CMP = [("llm", "hyper"), ("llm", "none"), ("llm", "immig"), ("vlm", "hyper"), ("table", "hyper"),
       ("llm", "llm_placebo"), ("llm", "llm_randids"), ("vlm", "vlm_placebo"),
       ("llm_nofo", "hyper"), ("llm_placebo", "hyper"), ("llm_randids", "llm_placebo"),
       ("vlm", "table"), ("vlm", "llm"), ("table", "llm"),
       ("vlm", "vlm_nolabel"), ("vlm", "vlm_wronglabel"), ("vlm", "vlm_blank"), ("vlm_blank", "llm_nofo"),
       ("vlm_nolabel", "vlm_blank"), ("vlm_wronglabel", "vlm_placebo")]
stats["cmp"] = {}
for a, b in CMP:
    r = paired(a, b)
    if r:
        stats["cmp"][f"{a}|{b}"] = r
        P(f"{a:12s} vs {b:15s} n={r['n_runs']:2d} diff={r['diff']:+7.1f} ({100*r['rel']:+5.1f}%) "
          f"runs {r['a_better_runs']}/{r['n_runs']} p={r['p_runs']:.2g} | env {r['a_better_env']}/{r['n_env']} p={r['p_env']:.2g}")

# ---------------------------------------------------------------- fidelity
P("\nFIDELITY (gemma3:12b): mean error by report fidelity")
stats["fid"] = {}
for a in ["llm", "table", "vlm"]:
    row = {}
    for fid in ["exact", "partial", "vague"]:
        sc = scores(a, fid=fid)
        if sc:
            row[fid] = (np.mean(list(sc.values())), len(sc))
    stats["fid"][a] = row
    P(f"{LABEL[a]:22s} " + "  ".join(f"{f}={m:.1f} (n={n})" for f, (m, n) in row.items()))
for a in ["llm", "table", "vlm"]:
    for fid in ["partial", "vague"]:
        r = paired(a, "hyper", ka={"fid": fid})
        if r:
            stats["cmp"][f"{a}@{fid}|hyper"] = r
            P(f"  {a}@{fid} vs hyper: diff={r['diff']:+.1f} ({100*r['rel']:+.1f}%) runs {r['a_better_runs']}/{r['n_runs']} p={r['p_runs']:.2g}")
        r = paired(a, a, ka={"fid": fid}, kb={"fid": "exact"})
        if r:
            stats["cmp"][f"{a}@{fid}|{a}@exact"] = r
            P(f"  {a}@{fid} vs {a}@exact: diff={r['diff']:+.1f} runs {r['a_better_runs']}/{r['n_runs']} p={r['p_runs']:.2g}")

# ---------------------------------------------------------------- model size and cost
P("\nMODEL SIZE (exact): mean error, seconds per call, tokens per call")
stats["size"] = {}
for m in ["gemma3:4b", "gemma3:12b", "gemma3:27b"]:
    for a in ["llm", "llm_placebo", "vlm"]:
        d = R.get((m, "exact", a), {})
        if not d:
            continue
        logs = [l for o in d.values() for l in o["logs"]]
        secs = np.mean([l["secs"] for l in logs]); tin = np.mean([l["in_tok"] for l in logs])
        tout = np.mean([l["out_tok"] for l in logs]); err = np.mean([score(o) for o in d.values()])
        stats["size"][f"{m}|{a}"] = {"err": err, "secs": secs, "in_tok": tin, "out_tok": tout, "n": len(d)}
        P(f"{m:11s} {a:12s} n={len(d):2d} err={err:7.1f} s/call={secs:5.2f} in_tok={tin:6.0f} out_tok={tout:5.0f}")
    for a, b in [("llm", "llm_placebo"), ("llm", "hyper"), ("vlm", "hyper")]:
        r = paired(a, b, ka={"model": m}, kb={"model": m})
        if r:
            stats["cmp"][f"{m}:{a}|{b}"] = r
            P(f"  {m} {a} vs {b}: diff={r['diff']:+.1f} ({100*r['rel']:+.1f}%) runs {r['a_better_runs']}/{r['n_runs']} p={r['p_runs']:.2g}")

# ---------------------------------------------------------------- action audit
P("\nACTION AUDIT (gemma3:12b, exact): how often the agent removed the right items")
sys.path.insert(0, HERE)
from dynknap import make_schedule
stats["audit"] = {}
for a in ["llm", "table", "vlm", "vlm_nolabel", "vlm_wronglabel", "vlm_blank", "llm_placebo", "vlm_placebo", "llm_nofo"]:
    d = R.get(key(a), {})
    if not d:
        continue
    prec, rec, adds, boosts, imms, badid = [], [], [], [], [], 0
    for s, o in d.items():
        sched = make_schedule(20, 200, s + 1)
        for l in o["logs"]:
            ch = sched[l["k"]]
            bad = {i for e in ch["events"] if e["kind"] in ("discontinued", "price_down") for i in e["items"]}
            dr = set(l["action"]["drop"])
            if dr:
                prec.append(len(dr & bad) / len(dr))
            if bad:
                rec.append(len(dr & bad) / len(bad))
            adds.append(len(l["action"]["add"])); boosts.append(l["action"]["boost"]); imms.append(l["action"]["immigrants"])
            try:
                raw = json.loads(l["raw"])
                badid += sum(1 for i in raw.get("drop", []) + raw.get("add", []) if not (0 <= int(i) < 200))
            except Exception:
                pass
    stats["audit"][a] = {"drop_precision": float(np.mean(prec)) if prec else None, "drop_recall": float(np.mean(rec)),
                         "mean_add": float(np.mean(adds)), "mean_boost": float(np.mean(boosts)),
                         "mean_immigrants": float(np.mean(imms)), "out_of_range_ids": badid}
    st = stats["audit"][a]
    P(f"{LABEL[a]:22s} drop precision={st['drop_precision'] if st['drop_precision'] is None else round(st['drop_precision'],2)} "
      f"recall={st['drop_recall']:.2f} adds/change={st['mean_add']:.2f} boost={st['mean_boost']:.2f} "
      f"immigrants={st['mean_immigrants']:.2f} invalid ids={badid}")

open(os.path.join(RES, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(stats, open(os.path.join(RES, "stats.json"), "w"), indent=1, default=float)

# ================================================================= figures
COL = {"none": "0.55", "immig": "0.35", "hyper": "#555555", "llm_nofo": "#9ecae1", "llm_placebo": "#c6dbef",
       "llm_randids": "#bcbddc", "vlm_placebo": "#fdd0a2", "llm": "#2171b5", "table": "#6a51a3", "vlm": "#d94801",
       "vlm_nolabel": "#fd8d3c", "vlm_wronglabel": "#fdae6b", "vlm_blank": "#feedde"}


def fig_main():
    arms = [a for a in MAIN if scores(a)]
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=200)
    for i, a in enumerate(arms):
        v = np.array(list(scores(a).values()))
        ax.boxplot(v, positions=[i], widths=0.6, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=COL[a], edgecolor="0.2"), medianprops=dict(color="k"))
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), v, s=5, color="k",
                   alpha=0.5, zorder=3)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([LABEL[a] for a in arms], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("mean error after a change\n(optimum - best since change)", fontsize=8)
    ax.axvspan(-0.5, 2.5, color="0.93", zorder=0); ax.axvspan(2.5, 6.5, color="#eef3fb", zorder=0)
    ax.axvspan(6.5, len(arms) - 0.5, color="#fff4e6", zorder=0)
    yl = ax.get_ylim()[1]
    for x, t in [(1, "classical"), (4.5, "controls"), (8, "agent reads report")]:
        ax.text(x, yl * 0.97, t, ha="center", va="top", fontsize=7.5, style="italic")
    ax.set_xlim(-0.5, len(arms) - 0.5)
    ax.tick_params(axis="y", labelsize=7)
    n = len(scores("llm"))
    ax.set_title(f"Gemma 3 12B, exact reports, {n} runs x 20 changes; dots = runs", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PAP, "fig_main.pdf")); fig.savefig(os.path.join(PAP, "fig_main.png"))


def fig_trace(seed=0):
    arms = ["none", "hyper", "llm_placebo", "llm", "vlm"]
    d = {a: R.get(key(a), {}).get(seed) for a in arms}
    if any(v is None for v in d.values()):
        return
    tau = 1500
    fig, ax = plt.subplots(figsize=(7.0, 2.9), dpi=200)
    # reconstruct per-evaluation error from env means is not possible; use env means as steps
    x = np.arange(22) * tau                 # environment k spans [k*tau, (k+1)*tau)
    tc = dict(COL, llm_placebo="#6baed6")
    for a in arms:
        e = list(d[a]["env_err"]) + [d[a]["env_err"][-1]]
        ax.step(x, e, where="post", color=tc[a], lw=1.7 if a in ("llm", "vlm") else 1.0, label=LABEL[a])
    ax.set_xlim(tau, 21 * tau)
    ymax = max(max(d[a]["env_err"][1:]) for a in arms)
    ax.set_ylim(0, ymax * 1.08)
    for k in range(1, 21):
        ax.axvline(k * tau, color="0.85", lw=0.5, zorder=0)
    ax.set_xlabel("evaluations (a change every 1500, grey lines)", fontsize=8)
    ax.set_ylabel("mean error in\nthe environment", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    ax.set_title(f"One run (seed {seed}): error in each of the 20 environments after a change", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PAP, "fig_trace.pdf")); fig.savefig(os.path.join(PAP, "fig_trace.png"))


def fig_fid_size():
    fids = ["exact", "partial", "vague"]
    have_f = any(scores(a, fid="partial") for a in ["llm", "table", "vlm"])
    have_s = any(R.get((m, "exact", "llm")) for m in ["gemma3:4b", "gemma3:27b"])
    if not (have_f or have_s):
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), dpi=200)
    h = np.mean(list(scores("hyper").values()))
    ax = axs[0]
    for a, mk in [("llm", "o"), ("table", "s"), ("vlm", "^")]:
        xs, ys, es = [], [], []
        for i, f in enumerate(fids):
            sc = scores(a, fid=f)
            if sc:
                v = np.array(list(sc.values())); xs.append(i); ys.append(v.mean()); es.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker=mk, color=COL[a], label=LABEL[a], capsize=3, lw=1.3)
    ax.axhline(h, color=COL["hyper"], ls="--", lw=1); ax.text(-0.1, h + 1, "hypermutation", fontsize=6.5, va="bottom", ha="left")
    ax.set_xlim(-0.2, 2.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["exact", "partial\n(half ids wrong)", "vague\n(no ids)"], fontsize=7)
    ax.set_ylabel("mean error after a change", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title("(a) Report fidelity (Gemma 3 12B)", fontsize=8); ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax = axs[1]
    ms = ["gemma3:4b", "gemma3:12b", "gemma3:27b"]
    for a, mk in [("llm", "o"), ("llm_placebo", "x"), ("vlm", "^")]:
        COLb = dict(COL, llm_placebo="#6baed6")
        xs, ys, es = [], [], []
        for i, m in enumerate(ms):
            dd = R.get((m, "exact", a), {})
            if dd:
                v = np.array([score(oo) for oo in dd.values()]); xs.append(i); ys.append(v.mean())
                es.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker=mk, color=COLb[a], label=LABEL[a], capsize=3, lw=1.3)
    ax.axhline(h, color=COL["hyper"], ls="--", lw=1); ax.text(0.5, h - 1.5, "hypermutation", fontsize=6.5, va="top", ha="center")
    ax.set_xlim(-0.2, 2.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["4B", "12B", "27B"], fontsize=7)
    ax.set_xlabel("Gemma 3 model size", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title("(b) Model size (exact reports)", fontsize=8); ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.text(0.5, -0.02, "bars: 95% CI of the mean over runs", ha="center", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(PAP, "fig_fid_size.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(PAP, "fig_fid_size.png"), bbox_inches="tight")




def fig_ablation():
    arms = ["vlm", "vlm_nolabel", "vlm_wronglabel", "vlm_blank", "vlm_placebo", "table"]
    arms = [a for a in arms if len(scores(a)) >= 2]
    if len(arms) < 3:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), dpi=200, gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    for i, a in enumerate(arms):
        v = np.array(list(scores(a).values()))
        ax.boxplot(v, positions=[i], widths=0.6, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=COL[a], edgecolor="0.2"), medianprops=dict(color="k"))
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), v, s=4, color="k", alpha=0.5, zorder=3)
    h = np.mean(list(scores("hyper").values()))
    ax.axhline(h, color=COL["hyper"], ls="--", lw=1); ax.text(-0.45, h + 3, "hypermutation", fontsize=6.5, ha="left", va="bottom")
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([LABEL[a] for a in arms], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("mean error after a change", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_title("(a) Tracking error", fontsize=8)
    ax = axs[1]
    au = stats["audit"]; aa = [a for a in arms if a in au]
    x = np.arange(len(aa))
    ax.bar(x - 0.2, [au[a]["drop_recall"] for a in aa], 0.38, color="#2171b5", label="recall")
    ax.bar(x + 0.2, [au[a]["drop_precision"] or 0 for a in aa], 0.38, color="#9ecae1", label="precision")
    ax.set_xticks(x); ax.set_xticklabels([LABEL[a].split(":")[0] for a in aa], fontsize=7)
    ax.set_ylim(0, 1.05); ax.tick_params(labelsize=7)
    ax.set_ylabel("fraction of devalued items" + chr(10) + "removed by the agent", fontsize=8); ax.legend(fontsize=6.5, frameon=False, loc="upper center")
    ax.set_title("(b) Did the agent remove the right items?", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PAP, "fig_ablation.pdf")); fig.savefig(os.path.join(PAP, "fig_ablation.png"))


fig_main(); fig_trace(); fig_fid_size(); fig_ablation()
