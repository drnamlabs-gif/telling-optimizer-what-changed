# Telling the Optimizer What Changed: data and figures

Data, figure scripts and figures for the paper *Telling the Optimizer What Changed: Language and Vision Agents for Evolutionary Dynamic Optimization* (Nam H. Le, University of Vermont).

An agent built around a frozen vision-language model (Gemma 3, 4B/12B/27B, run locally at temperature 0) reads a report of each change in a dynamic optimization problem (0/1 knapsack, flow-shop scheduling, vehicle routing), as text, a table or a chart, and acts on the population of a steady-state genetic algorithm. The agent is given no response rule for the problem, only a description of the problem and the interventions it may use.

## Contents

| Path | What it holds |
|---|---|
| `data/runs/*.json` | Knapsack: 690 runs, one file per (model, report fidelity, arm, seed). `env_err` is the error of each of the 21 environments (optimum minus best fitness found since the change); `logs` holds, for every change, the action the agent returned, its raw JSON output, tokens in/out and seconds per call. |
| `data/schedules.json` | The 20 changes of each of the 30 runs: true events, the perturbed events of the partial condition, and the exact, partial and vague reports. |
| `data/summary.txt`, `data/stats.json` | All summary statistics and paired Wilcoxon tests reported in the paper. |
| `data/runs_flow/*.json`, `data/runs_vrp/*.json` | Flow shop and vehicle routing: 510 runs each, same naming. `env_mean_best` and `env_min_best` are the mean and the minimum, over each environment, of the best objective value since the change (minimised). In `logs`, `reinsert` lists the jobs or customers moved to their best position; `front` and `back` are unused and always empty. |
| `data/schedules_flow.json`, `data/schedules_vrp.json` | The 20 changes of each of the 30 runs of these problems, in the same format. |
| `data/flow_ref.json`, `data/vrp_ref.json`, `data/knap_opt.json` | Iterated-greedy reference value of each environment (flow shop, routing); exact optimum of each post-change environment (knapsack). |
| `data/summary_flow.txt`, `data/summary_vrp.txt`, `data/stats_*.json`, `data/cross.json` | Summary statistics, paired tests and action audits of these problems, and the cross-problem contrasts. |
| `scripts/analyze_ext.py`, `scripts/fig_cross.py` | Statistics of flow shop and routing; Fig. 7 and Table IV. |
| `scripts/analyze.py` | Statistics and Figs. 3-6. |
| `scripts/tables.py` | Tables I-III, including the action audit (recall, precision, decoy share). |
| `figures/` | All figures of the paper (Figs. 1-2 are a diagram and one logged example). |
| `tables/` | The LaTeX tables as generated. |

File names: `<model>_<fidelity>_<arm>_s<seed>.json`. Classical arms do not call a model and use `none` as model.

| Arm | Meaning |
|---|---|
| `none`, `immig`, `hyper` | no response, random immigrants (30%), hypermutation (x10 for 10 generations) |
| `llm` (L1), `table` (V0), `vlm` (V1) | agent reads the text report, a table, a chart |
| `llm_nofo` (L0) | agent told only that a change happened |
| `llm_placebo` (P1), `vlm_placebo` (Vp) | report or chart of a different change |
| `llm_randids` (P2) | true report, chosen item ids replaced at random |
| `vlm_nolabel` (A1), `vlm_wronglabel` (A2), `vlm_blank` (A3) | chart without id labels, with decoy labels, blank |

## Reproduce the numbers and figures

```
pip install numpy scipy matplotlib
cd scripts
python analyze.py     # data/summary.txt, data/stats.json, figures/fig_main, fig_trace, fig_fid_size, fig_ablation
python tables.py      # tables/tab_main.tex, tab_vision.tex, tab_size.tex
python analyze_ext.py flow
python analyze_ext.py vrp
python fig_cross.py   # figures/fig_cross, tables/tab_cross.tex, data/cross.json
```

## License

Data and figures: CC BY 4.0. Scripts: MIT.
