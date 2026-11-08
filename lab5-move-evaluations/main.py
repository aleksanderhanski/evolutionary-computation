import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# helpers.py lives one level up, shared by all labs; lab1 random solutions are the starting
# solutions, lab3 steepest local search is the baseline
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "lab1-greedy-heuristics"))
sys.path.append(str(ROOT / "lab3-local-search"))

from helpers import DATA_DIR, load_data, distance_matrix, objective, check_solution, plot_solution
from random_solution import random_solution
from local_search import steepest
from lm_local_search import lm_steepest

LAB_DIR = Path(__file__).resolve().parent
PLOTS_DIR = LAB_DIR / "plots"
RESULTS_DIR = LAB_DIR / "results"
LAB4_RESULTS_DIR = ROOT / "lab4-candidate-moves" / "results"


def run(method, starts, n):
    # one local search per starting solution, only the local search is timed
    results, times, stats = [], [], []
    for start_path in starts:
        t0 = time.perf_counter()
        path, st = method(start_path)
        times.append(time.perf_counter() - t0)
        check_solution(path, n)
        results.append((objective(D, costs, path), path))
        stats.append(st)

    values = [value for value, _ in results]
    best_value, best_path = min(results)
    times_ms = 1000 * np.array(times)
    summary = {"min": min(values), "max": max(values), "avg": float(np.mean(values)),
               "time_min": float(times_ms.min()), "time_max": float(times_ms.max()),
               "time_avg": float(times_ms.mean()), "best_path": [int(v) for v in best_path]}
    # applied moves, evaluated moves (deltas) and, for LM, browsed LM entries and full
    # evaluations of the neighborhood per run
    for key in stats[0]:
        summary[f"{key}_avg"] = float(np.mean([st[key] for st in stats]))
    return summary


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "TSPA"
    df = load_data(DATA_DIR / f"{name}.csv")

    D = distance_matrix(df)
    costs = df["cost"].to_numpy(dtype=np.int64)
    n = len(D)

    # 200 random starting solutions, same seed as in labs 1, 3 and 4, so they are the same solutions
    start_rng = np.random.default_rng(42)
    starts = [random_solution(D, costs, start_rng) for _ in range(n)]

    methods = {
        "ls_steepest_edges_random": lambda path: steepest(D, costs, path, "edges"),
        "ls_steepest_lm_random": lambda path: lm_steepest(D, costs, path),
    }
    summary = {}
    for method_name, method in methods.items():
        summary[method_name] = run(method, starts, n)

    for method_name, r in summary.items():
        print(f"{name} {method_name}: min={r['min']} max={r['max']} avg={r['avg']:.1f} "
              f"time={r['time_avg']:.2f}ms ({r['time_min']:.2f}-{r['time_max']:.2f})")
        print("best path:", r["best_path"])

    # previous methods: labs 1-3 (stored in the lab4 results) and the candidate moves of lab 4
    with open(LAB4_RESULTS_DIR / f"{name}.json") as f:
        lab4 = json.load(f)
    previous = dict(lab4["previous"])
    for method_name in ["ls_steepest_candidates_random", "ls_steepest_candidates_greedy"]:
        previous[method_name] = lab4["methods"][method_name]

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump({"methods": summary, "previous": previous}, f, indent=1)

    # best solution of each method, one plot per method
    PLOTS_DIR.mkdir(exist_ok=True)
    for method_name, r in summary.items():
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        points = plot_solution(df, r["best_path"], ax, f"{name} {method_name}  (objective {r['min']})")
        colorbar = fig.colorbar(points, ax=ax, shrink=0.6, label="node cost")
        colorbar.outline.set_visible(False)
        fig.suptitle("hollow = not selected, bigger/darker = higher cost", x=0.02, ha="left", fontsize=9)

        plot_path = PLOTS_DIR / f"{name}_{method_name}.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print("saved plot:", plot_path)
