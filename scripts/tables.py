# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# LaTeX tables for the paper, generated from data/runs/*.json (no hand-typed numbers).
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dynknap import make_schedule

RES = os.path.join(HERE, "..", "data", "runs")
OUT = os.path.join(HERE, "..", "tables")


def load(model, fid, arm):
    m = "none" if arm in ("none", "immig", "hyper") else model.replace(":", "-")
    if m == "none":
        fs = glob.glob(os.path.join(RES, f"*_{arm}_s*.json"))
        fs = [f for f in fs if os.path.basename(f).split("_exact_")[-1].rsplit("_s", 1)[0] == arm]
    else:
        fs = glob.glob(os.path.join(RES, f"{m}_{fid}_{arm}_s*.json"))
    return {json.load(open(f))["seed"]: json.load(open(f)) for f in fs}


sc = lambda o: float(np.mean(o["env_err"][1:]))
wo = lambda o: float(np.max(o["env_err"][1:]))
HY = load("", "exact", "hyper")


def pstr(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"$<10^{{{e + 1}}}$"
    return f"{p:.3f}"


def row(label, d):
    S = sorted(set(d) & set(HY))
    x = np.array([sc(d[s]) for s in S]); h = np.array([sc(HY[s]) for s in S])
    w = np.array([wo(d[s]) for s in S])
    if d is HY:
        cmp = "--- & --- & ---"
    else:
        p = wilcoxon(x, h).pvalue
        cmp = f"{100 * (x.mean() - h.mean()) / h.mean():+.0f}\\% & {(x < h).sum()}/{len(S)} & {pstr(p)}"
    return f"{label} & {x.mean():.1f} & {x.std(ddof=1):.1f} & {w.mean():.0f} & {cmp} \\\\"


M = "gemma3:12b"
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Tracking error after a change (Gemma 3 12B, exact reports, 30 runs of 20 changes). Error is the mean over the post-change environments of the optimum minus the best fitness found since the change; worst is the error in the worst environment of a run, averaged over runs. The last three columns compare each arm with hypermutation on the same runs (Wilcoxon signed-rank test).}",
     r"\label{tab:main}", r"\setlength{\tabcolsep}{3.5pt}", r"\footnotesize",
     r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
     r"Arm & Error & SD & Worst & vs.\ hyper & Runs better & $p$ \\", r"\midrule",
     r"\multicolumn{7}{l}{\emph{Classical responses}} \\"]
L += [row("No response", load(M, "exact", "none")), row("Random immigrants", load(M, "exact", "immig")),
      row("Hypermutation", HY), r"\multicolumn{7}{l}{\emph{Controls}} \\",
      row("L0: no report", load(M, "exact", "llm_nofo")), row("P1: report of another change", load(M, "exact", "llm_placebo")),
      row("P2: true report, ids scrambled", load(M, "exact", "llm_randids")), row("Vp: chart of another change", load(M, "exact", "vlm_placebo")),
      r"\multicolumn{7}{l}{\emph{Agent reads the change}} \\",
      row("L1: text report", load(M, "exact", "llm")), row("V0: table", load(M, "exact", "table")),
      row("V1: chart", load(M, "exact", "vlm")),
      r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(os.path.join(OUT, "tab_main.tex"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- vision ablation table
def audit(d, decoy=False):
    prec, rec, dshare = [], [], []
    for s, o in d.items():
        sch = make_schedule(20, 200, s + 1); rng = np.random.default_rng(s + 777)
        for l in o["logs"]:
            ch = sch[l["k"]]; dec = set()
            bad = {i for e in ch["events"] if e["kind"] in ("discontinued", "price_down") for i in e["items"]}
            if decoy:
                for e in ch["events"]:
                    if e["kind"] != "capacity":
                        ids = np.array(e["items"])
                        dec |= set(int(i) for i in rng.choice(np.setdiff1d(np.arange(200), ids), len(ids), replace=False))
            dr = set(l["action"]["drop"])
            if bad:
                rec.append(len(dr & bad) / len(bad))
            if dr:
                prec.append(len(dr & bad) / len(dr))
                if decoy:
                    dshare.append(len(dr & dec) / len(dr))
    return np.mean(rec), np.mean(prec), (np.mean(dshare) if decoy else None)


L = [r"\begin{table}[t]", r"\centering",
     r"\caption{What the vision agent reads (Gemma 3 12B, exact changes, 30 runs). Recall is the fraction of discontinued and devalued items that the agent removed; precision is the fraction of removed items that were discontinued or devalued. The comparison column tests each arm against the full chart V1.}",
     r"\label{tab:vision}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
     r"\begin{tabular}{lccccc}", r"\toprule",
     r"Input & Error & Recall & Precision & vs.\ V1 & $p$ \\", r"\midrule"]
V1 = load(M, "exact", "vlm")
for lab, arm in [("V1: labelled chart", "vlm"), ("A1: no labels", "vlm_nolabel"), ("A2: decoy labels", "vlm_wronglabel"),
                 ("A3: blank chart", "vlm_blank"), ("Vp: chart of another change", "vlm_placebo"),
                 ("V0: same content as table", "table"), ("L1: text report", "llm")]:
    d = load(M, "exact", arm)
    r_, p_, ds = audit(d, decoy=(arm == "vlm_wronglabel"))
    S = sorted(set(d) & set(V1)); x = np.array([sc(d[s]) for s in S]); v = np.array([sc(V1[s]) for s in S])
    cmp = "--- & ---" if arm == "vlm" else f"{100 * (x.mean() - v.mean()) / v.mean():+.0f}\\% & {pstr(wilcoxon(x, v).pvalue)}"
    L.append(f"{lab} & {x.mean():.1f} & {r_:.2f} & {p_:.2f} & {cmp} \\\\")
    if ds is not None:
        decoy_share = ds
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "tab_vision.tex"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- model size table
def sign(d):
    r = {"discontinued": [0, 0, 0], "price_down": [0, 0, 0], "price_up": [0, 0, 0]}
    for s, o in d.items():
        sch = make_schedule(20, 200, s + 1)
        for l in o["logs"]:
            for e in sch[l["k"]]["events"]:
                if e["kind"] in r:
                    it = set(e["items"]); r[e["kind"]][0] += len(it)
                    r[e["kind"]][1] += len(it & set(l["action"]["drop"])); r[e["kind"]][2] += len(it & set(l["action"]["add"]))
    return {k: (v[1] / v[0], v[2] / v[0]) for k, v in r.items()}


L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Model size (Gemma 3, exact reports, 30 runs each). Error as in Table~\ref{tab:main}. The middle columns give the fraction of affected items that the agent removed or inserted, by kind of event. Tokens are per call; seconds per call were measured on a shared local server and include queueing.}",
     r"\label{tab:size}", r"\setlength{\tabcolsep}{2.6pt}", r"\footnotesize",
     r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{llccccccc}", r"\toprule",
     r" & & & \multicolumn{2}{c}{Discontinued} & \multicolumn{2}{c}{Price drop} & & \\",
     r"Model & Input & Error & rem. & ins. & rem. & ins. & Tok.\ in/out & s/call \\", r"\midrule"]
size = {}
for m in ["gemma3:4b", "gemma3:12b", "gemma3:27b"]:
    for lab, arm in [("text", "llm"), ("chart", "vlm"), ("other text", "llm_placebo")]:
        d = load(m, "exact", arm)
        g = sign(d)
        logs = [l for o in d.values() for l in o["logs"]]
        e = np.mean([sc(o) for o in d.values()])
        size[(m, arm)] = (e, g)
        L.append(f"{m.split(':')[1].upper()} & {lab} & {e:.1f} & {g['discontinued'][0]:.2f} & {g['discontinued'][1]:.2f} & "
                 f"{g['price_down'][0]:.2f} & {g['price_down'][1]:.2f} & "
                 f"{np.mean([l['in_tok'] for l in logs]):.0f}/{np.mean([l['out_tok'] for l in logs]):.0f} & {np.mean([l['secs'] for l in logs]):.1f} \\\\")
    if m != "gemma3:27b":
        L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(os.path.join(OUT, "tab_size.tex"), "w").write("\n".join(L) + "\n")
print("decoy share of removed ids per change (A2):", round(decoy_share, 3))
for k, (e, g) in size.items():
    print(k, round(e, 1), {a: tuple(round(x, 2) for x in b) for a, b in g.items()})
