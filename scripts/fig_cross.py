# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Cross-problem comparison: knapsack (exact optimum), flow shop and vehicle routing (best-known reference).
# Score of a run = mean error over the 20 post-change environments, as a percentage of the optimum or
# reference (knapsack: error / mean optimum). Every contrast is paired by seed.
# Writes figures/fig_cross.pdf/png, tables/tab_cross.tex and data/cross.json.
import glob, json, os
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "data")
PAP = os.path.join(HERE, "..", "figures")
TAB = os.path.join(HERE, "..", "tables")
CHEAP = ("none", "immig", "hyper")


def key(o):
    return ("none" if o["arm"] in CHEAP else o["model"], o["fid"], o["arm"])


def load_knap():
    S = {}
    for fn in glob.glob(os.path.join(RES, "runs", "*.json")):
        o = json.load(open(fn))
        o.setdefault("model", "none"); o.setdefault("fid", "exact")
        err = np.array(o["env_err"][1:], float)
        S.setdefault(key(o), {})[o["seed"]] = (err, None)
    return S


def load_ext(prob):
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(RES, f"runs_{prob}", "*.json"))]
    ref = {int(k): np.array(v) for k, v in json.load(open(os.path.join(RES, f"{prob}_ref.json"))).items()}
    for o in runs:
        ref[o["seed"]] = np.minimum(ref[o["seed"]], o["env_min_best"])
    S = {}
    for o in runs:
        r = ref[o["seed"]][1:]
        S.setdefault(key(o), {})[o["seed"]] = float(100 * np.mean(np.array(o["env_mean_best"][1:]) - r) / np.mean(r))
    return S


def knap_opt(seed):
    """Exact optimum of the 20 post-change environments of knapsack seed `seed`."""
    from dynknap import DynKnap
    f = DynKnap(n=200, tau=1, n_changes=20, inst_seed=seed, sched_seed=seed + 1)
    o = []
    for ch in f.sched:
        f._apply(ch)
        o.append(f.opt)
    return np.array(o, float)


def knap_scores():
    raw = load_knap()
    cache = os.path.join(RES, "knap_opt.json")
    opts = {int(a): np.array(b) for a, b in json.load(open(cache)).items()} if os.path.exists(cache) else {}
    for s in {s for d in raw.values() for s in d} - set(opts):
        opts[s] = knap_opt(s)
    json.dump({s: v.tolist() for s, v in opts.items()}, open(cache, "w"))
    return {k: {s: float(100 * err.mean() / opts[s].mean()) for s, (err, _) in d.items()} for k, d in raw.items()}


PROBS = [("knapsack", knap_scores), ("flow shop", lambda: load_ext("flow")), ("vehicle routing", lambda: load_ext("vrp"))]
ARMS = [("immig", "Random immigrants"), ("hyper", "Hypermutation"), ("llm_nofo", "L0 no report"),
        ("llm_placebo", "P1 placebo report"), ("llm_randids", "P2 scrambled targets"), ("llm", "L1 text report"),
        ("table", "V0 table"), ("vlm", "V1 chart"), ("vlm_placebo", "Vp placebo chart"),
        ("vlm_wronglabel", "A2 decoy labels")]
GROUP = {"immig": 0, "hyper": 0, "llm_nofo": 1, "llm_placebo": 1, "llm_randids": 1, "vlm_placebo": 1,
         "vlm_wronglabel": 1, "llm": 2, "table": 2, "vlm": 2}
COL = {0: "#8a8a8a", 1: "#c2703d", 2: "#2a6fb0"}
CONTRASTS = [("llm", "none"), ("llm_nofo", "none"), ("llm", "hyper"), ("llm", "llm_nofo"), ("llm", "llm_placebo"), ("llm", "llm_randids"),
             ("vlm", "vlm_placebo"), ("vlm", "vlm_wronglabel"), ("table", "llm_nofo"), ("vlm", "none"),
             ("hyper", "none"), ("llm_nofo", "none")]


def k(arm):
    return ("none", "exact", arm) if arm in CHEAP else ("gemma3:12b", "exact", arm)


def paired(S, a, b):
    da, db = S.get(k(a), {}), S.get(k(b), {})
    s = sorted(set(da) & set(db))
    if len(s) < 5:
        return None
    x, y = np.array([da[i] for i in s]), np.array([db[i] for i in s])
    p = float(wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
    d = 100 * (x / y - 1)
    return {"n": len(s), "mean_a": float(x.mean()), "mean_b": float(y.mean()),
            "rel": float(100 * (x.mean() / y.mean() - 1)), "rel_ci": float(1.96 * d.std(ddof=1) / np.sqrt(len(s))),
            "rel_paired": float(d.mean()), "wins": int((x < y).sum()), "p": p}


out = {}
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for ax, (name, fn) in zip(axes, PROBS):
    S = fn()
    out[name] = {f"{a}_vs_{b}": paired(S, a, b) for a, b in CONTRASTS}
    out[name]["mean"] = {a: float(np.mean(list(S[k(a)].values()))) for a in ["none"] + [x for x, _ in ARMS] if k(a) in S}
    for i, (arm, lab) in enumerate(ARMS):
        c = paired(S, arm, "none")
        if c is None:
            continue
        y = len(ARMS) - 1 - i
        ax.errorbar(c["rel_paired"], y, xerr=c["rel_ci"], fmt="o", ms=5, color=COL[GROUP[arm]], capsize=2, lw=1.2)
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_title(f"{name} (n={len(S.get(k('none'), {}))} runs)", fontsize=10)
    ax.set_xlabel("change in error vs no response (%)")
    ax.grid(axis="x", color="0.9", lw=0.6)
axes[0].set_yticks(range(len(ARMS)))
axes[0].set_yticklabels([lab for _, lab in ARMS][::-1], fontsize=9)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=COL[g], label=l) for g, l in
     ((0, "classical response"), (1, "control"), (2, "agent reading the change"))]
fig.legend(handles=h, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.55, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(PAP, f"fig_cross.{ext}"), dpi=200, bbox_inches="tight")
json.dump(out, open(os.path.join(RES, "cross.json"), "w"), indent=1)
for name in out:
    print(name, {a: round(v, 2) for a, v in out[name]["mean"].items()})
    for c, v in out[name].items():
        if c != "mean" and v:
            print(f"  {c:28s} rel={v['rel']:+6.1f}% wins {v['wins']}/{v['n']} p={v['p']:.1e}")

# ------------------------------------------------------------ LaTeX table of the key contrasts
ROWS = [("llm", "none", "L1 text report vs no response"), ("llm", "hyper", "L1 text report vs hypermutation"),
        ("llm_nofo", "none", "L0 no report vs no response"), ("hyper", "none", "Hypermutation vs no response"),
        ("llm", "llm_nofo", "L1 text report vs L0 no report"), ("llm", "llm_placebo", "L1 vs P1 placebo report"),
        ("llm", "llm_randids", "L1 vs P2 scrambled targets"), ("vlm", "vlm_placebo", "V1 chart vs Vp placebo chart"),
        ("vlm", "vlm_wronglabel", "V1 chart vs A2 decoy labels")]


def cell(c):
    if c is None:
        return "& --"
    p = c["p"]
    ps = "<10^{-8}" if p < 1e-8 else (f"={p:.2f}" if p >= 0.01 else "<" + f"10^{{{int(np.floor(np.log10(p))) + 1}}}")
    return f"& ${c['rel']:+.0f}$ & {c['wins']}/{c['n']} & ${ps}$"


L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Paired contrasts on the three problems (Gemma 3 12B, exact reports). $\Delta$ is the change in mean error of the first arm relative to the second, in per cent (negative: first arm better); wins is the number of runs in which the first arm has the lower error; $p$ is from the Wilcoxon signed-rank test over runs. Knapsack errors are divided by the mean optimum of the run, so values differ slightly from Table~\ref{tab:main}.}",
     r"\label{tab:cross}", r"\begin{tabular}{l rrr rrr rrr}", r"\toprule",
     r" & \multicolumn{3}{c}{Knapsack} & \multicolumn{3}{c}{Flow shop} & \multicolumn{3}{c}{Vehicle routing}\\",
     r"Contrast & $\Delta$ (\%) & wins & $p$ & $\Delta$ (\%) & wins & $p$ & $\Delta$ (\%) & wins & $p$\\", r"\midrule"]
for i, (a, b, lab) in enumerate(ROWS):
    if i == 4:
        L.append(r"\midrule")
    L.append(lab + " " + " ".join(cell(out[p][f"{a}_vs_{b}"]) for p, _ in PROBS) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(os.path.join(TAB, "tab_cross.tex"), "w").write("\n".join(L) + "\n")
