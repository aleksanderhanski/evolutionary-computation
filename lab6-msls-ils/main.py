import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# helpers.py lives one level up, shared by all labs; lab1 random solutions are the starting
# solutions, lab5 steepest local search with the list of moves is the basic local search
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "lab1-greedy-heuristics"))
sys.path.append(str(ROOT / "lab5-move-evaluations"))

from helpers import DATA_DIR, load_data, distance_matrix, objective, check_solution, plot_solution
from msls_ils import msls, ils

LAB_DIR = Path(__file__).resolve().parent
PLOTS_DIR = LAB_DIR / "plots"
RESULTS_DIR = LAB_DIR / "results"
LAB5_RESULTS_DIR = ROOT / "lab5-move-evaluations" / "results"

N_RUNS = 20
MSLS_STARTS = 400


def run(method, n):
    # N_RUNS independent runs of the method, each run is timed as a whole
    results, times, ls_runs = [], [], []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        path, st = method()
        times.append(time.perf_counter() - t0)
        check_solution(path, n)
        results.append((objective(D, costs, path), path))
        ls_runs.append(st["ls_runs"])

    values = [value for value, _ in results]
    best_value, best_path = min(results)
    return {"min": min(values), "max": max(values), "avg": float(np.mean(values)),
            "time_min": float(min(times)), "time_max": float(max(times)),
            "time_avg": float(np.mean(times)),  # [s]
            "ls_runs_min": min(ls_runs), "ls_runs_max": max(ls_runs),
            "ls_runs_avg": float(np.mean(ls_runs)), "best_path": [int(v) for v in best_path]}


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "TSPA"
    df = load_data(DATA_DIR / f"{name}.csv")

    D = distance_matrix(df)
    costs = df["cost"].to_numpy(dtype=np.int64)
    n = len(D)

    summary = {}
    msls_rng = np.random.default_rng(42)
    summary["msls"] = run(lambda: msls(D, costs, MSLS_STARTS, msls_rng), n)

    # ILS gets the average running time of MSLS on this instance
    time_limit = summary["msls"]["time_avg"]
    ils_rng = np.random.default_rng(43)
    summary["ils"] = run(lambda: ils(D, costs, time_limit, ils_rng), n)

    for method_name, r in summary.items():
        print(f"{name} {method_name}: min={r['min']} max={r['max']} avg={r['avg']:.1f} "
              f"time={r['time_avg']:.2f}s ({r['time_min']:.2f}-{r['time_max']:.2f}) "
              f"LS runs={r['ls_runs_avg']:.1f} ({r['ls_runs_min']}-{r['ls_runs_max']})")
        print("best path:", r["best_path"])

    # previous methods: labs 1-5 (summary tables only)
    with open(LAB5_RESULTS_DIR / f"{name}.json") as f:
        lab5 = json.load(f)
    previous = dict(lab5["previous"])
    previous.update(lab5["methods"])
    # times of the previous methods measured again on this machine (retime_previous.py)
    times_path = RESULTS_DIR / f"previous_times_{name}.json"
    if times_path.exists():
        with open(times_path) as f:
            for method_name, times in json.load(f).items():
                previous[method_name] = {**previous[method_name], **times}

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump({"time_limit": time_limit, "methods": summary, "previous": previous}, f, indent=1)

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
