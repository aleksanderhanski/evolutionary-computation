import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# helpers.py lives one level up, shared by all labs; lab1 random solutions are the starting
# solutions, lab3 greedy local search (two-edges exchange) gives the local optima
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "lab1-greedy-heuristics"))
sys.path.append(str(ROOT / "lab3-local-search"))

from helpers import DATA_DIR, load_data, distance_matrix, objective, check_solution
from random_solution import random_solution
from local_search import greedy

LAB_DIR = Path(__file__).resolve().parent
PLOTS_DIR = LAB_DIR / "plots"
RESULTS_DIR = LAB_DIR / "results"
LAB6_RESULTS_DIR = ROOT / "lab6-msls-ils" / "results"

N_OPTIMA = 1000


def edge_set(path):
    # undirected edges of the cycle, the last node is connected back to the first
    return {frozenset((path[i - 1], path[i])) for i in range(len(path))}


def common_edges(x, y):
    return len(x["edges"] & y["edges"])


def common_nodes(x, y):
    return len(x["nodes"] & y["nodes"])


MEASURES = {"edges": common_edges, "nodes": common_nodes}
MEASURE_LABEL = {"edges": "common edges", "nodes": "common selected nodes"}
VERSION_LABEL = {"avg": "average similarity to the other 999 local optima",
                 "best": "similarity to the best of the 1000 local optima",
                 "very_good": "similarity to the best solution of ILS (Lab 6)"}


def plot(name, measure, version, f, sim, r):
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.scatter(f, sim, s=14, color="#3987e5", alpha=0.6, edgecolors="white", linewidths=0.4)
    ax.set_title(f"{name}: {VERSION_LABEL[version]}\n{MEASURE_LABEL[measure]}, "
                 f"correlation r = {r:.3f}", fontsize=10, loc="left")
    ax.set_xlabel("objective function", fontsize=9, color="#52514e")
    y_label = f"average number of {MEASURE_LABEL[measure]}" if version == "avg" \
        else f"number of {MEASURE_LABEL[measure]}"
    ax.set_ylabel(y_label, fontsize=9, color="#52514e")
    ax.tick_params(labelsize=8, colors="#52514e")
    ax.grid(color="#ecebe8", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#d6d4cf")
    plot_path = PLOTS_DIR / f"{name}_{measure}_{version}.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print("saved plot:", plot_path)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "TSPA"
    df = load_data(DATA_DIR / f"{name}.csv")
    D = distance_matrix(df)
    costs = df["cost"].to_numpy(dtype=np.int64)
    n = len(D)

    # 1000 local optima: greedy local search (Lab 3, inter-route exchange + two-edges exchange)
    # from 1000 random solutions
    start_rng = np.random.default_rng(42)
    ls_rng = np.random.default_rng(123)
    optima = []
    for t in range(N_OPTIMA):
        path, _ = greedy(D, costs, random_solution(D, costs, start_rng), "edges", ls_rng)
        check_solution(path, n)
        optima.append({"path": path, "f": objective(D, costs, path),
                       "nodes": set(path), "edges": edge_set(path)})
        if (t + 1) % 100 == 0:
            print(f"{name}: {t + 1} local optima", flush=True)
    f = np.array([x["f"] for x in optima])

    # the good solutions: (1) the best of the 1000 local optima,
    # (2) the best solution of the best method so far, ILS from Lab 6
    best = int(np.argmin(f))
    with open(LAB6_RESULTS_DIR / f"{name}.json") as file:
        ils_path = json.load(file)["methods"]["ils"]["best_path"]
    very_good = {"path": ils_path, "f": objective(D, costs, ils_path),
                 "nodes": set(ils_path), "edges": edge_set(ils_path)}

    summary = {"n_optima": N_OPTIMA, "f_min": int(f.min()), "f_max": int(f.max()), "f_avg": float(f.mean()),
               "n_distinct": len({frozenset(x["edges"]) for x in optima}),
               "best_path": [int(v) for v in optima[best]["path"]], "very_good_f": very_good["f"],
               "very_good_path": [int(v) for v in ils_path], "charts": {}, "best_vs_very_good": {}}
    PLOTS_DIR.mkdir(exist_ok=True)
    for measure, similarity in MEASURES.items():
        # similarity of every pair of local optima, the diagonal (a solution with itself) is not used
        S = np.zeros((N_OPTIMA, N_OPTIMA))
        for i in range(N_OPTIMA):
            for j in range(i + 1, N_OPTIMA):
                S[i, j] = S[j, i] = similarity(optima[i], optima[j])

        others = [i for i in range(N_OPTIMA) if i != best]  # the best solution itself is left out
        charts = {
            "avg": (f, S.sum(axis=1) / (N_OPTIMA - 1)),
            "best": (f[others], S[best, others]),
            "very_good": (f, np.array([similarity(x, very_good) for x in optima])),
        }
        for version, (fx, sim) in charts.items():
            r = float(np.corrcoef(fx, sim)[0, 1])  # Pearson correlation coefficient
            order = np.argsort(fx, kind="stable")
            summary["charts"][f"{measure}_{version}"] = {
                "n_points": len(fx), "correlation": r,
                "sim_min": float(sim.min()), "sim_max": float(sim.max()), "sim_avg": float(sim.mean()),
                # average similarity of the 100 best and of the 100 worst points of the chart
                "sim_avg_best_100": float(sim[order[:100]].mean()),
                "sim_avg_worst_100": float(sim[order[-100:]].mean())}
            print(f"{name} {measure} {version}: r={r:.4f} similarity avg={sim.mean():.2f} "
                  f"({sim.min():.2f}-{sim.max():.2f}) points={len(fx)}")
            plot(name, measure, version, fx, sim, r)
        summary["best_vs_very_good"][measure] = similarity(optima[best], very_good)

    print(f"{name}: objective avg={f.mean():.1f} ({f.min()}-{f.max()}), "
          f"distinct local optima={summary['n_distinct']}, ILS best={very_good['f']}")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}.json", "w") as file:
        json.dump(summary, file, indent=1)
    # all local optima, so that the charts can be checked
    with open(RESULTS_DIR / f"{name}_local_optima.json", "w") as file:
        json.dump([{"f": x["f"], "path": [int(v) for v in x["path"]]} for x in optima], file)
