import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# helpers.py lives one level up, shared by all labs; lab1 random solutions are the initial
# solutions, lab2 greedy heuristics are the repair, lab5 steepest local search with the list of moves
# is the local search, lab7 destroy and repair operators of LNS are used by operator 2 and the mutation
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "lab1-greedy-heuristics"))
sys.path.append(str(ROOT / "lab2-greedy-regret-heuristics"))
sys.path.append(str(ROOT / "lab5-move-evaluations"))
sys.path.append(str(ROOT / "lab7-lns"))

from helpers import DATA_DIR, load_data, distance_matrix, objective, check_solution, plot_solution
from lns import repair_greedy_cycle, repair_nearest_neighbor
from hea import hea, RECOMBINE

LAB_DIR = Path(__file__).resolve().parent
PLOTS_DIR = LAB_DIR / "plots"
RESULTS_DIR = LAB_DIR / "results"
LAB6_RESULTS_DIR = ROOT / "lab6-msls-ils" / "results"
LAB7_RESULTS_DIR = ROOT / "lab7-lns" / "results"

N_RUNS = 20

# repair: the best greedy heuristic of Lab 2 for the given instance, as in LNS (Lab 7)
REPAIR = {"TSPA": repair_greedy_cycle, "TSPB": repair_nearest_neighbor}

# (recombination operator, local search after recombination, mutation of copies)
VERSIONS = {
    "hea_op1_ls": ("op1", True, True),
    "hea_op2_ls": ("op2", True, True),
    "hea_op2_nols": ("op2", False, True),
    # operator 2 without the mutation of copies: the algorithm as first proposed
    "hea_op2_ls_nomut": ("op2", True, False),
    "hea_op2_nols_nomut": ("op2", False, False),
}


def run(method, n):
    # N_RUNS independent runs of the method, each run is timed as a whole
    results, times, stats = [], [], []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        path, st = method()
        times.append(time.perf_counter() - t0)
        check_solution(path, n)
        results.append((objective(D, costs, path), path))
        stats.append(st)

    values = [value for value, _ in results]
    best_value, best_path = min(results)
    summary = {"min": min(values), "max": max(values), "avg": float(np.mean(values)),
               "time_min": float(min(times)), "time_max": float(max(times)),
               "time_avg": float(np.mean(times)),  # [s]
               "best_path": [int(v) for v in best_path]}
    # iterations of the main loop, accepted offspring, ... per run
    for key in stats[0]:
        summary[f"{key}_min"] = min(st[key] for st in stats)
        summary[f"{key}_max"] = max(st[key] for st in stats)
        summary[f"{key}_avg"] = float(np.mean([st[key] for st in stats]))
    return summary


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "TSPA"
    df = load_data(DATA_DIR / f"{name}.csv")

    D = distance_matrix(df)
    costs = df["cost"].to_numpy(dtype=np.int64)
    n = len(D)

    with open(LAB6_RESULTS_DIR / f"{name}.json") as f:
        lab6 = json.load(f)
    with open(LAB7_RESULTS_DIR / f"{name}.json") as f:
        lab7 = json.load(f)

    # time limit: the average running time of MSLS in Lab 6 (the same time as ILS and LNS got)
    time_limit = lab6["methods"]["msls"]["time_avg"]

    summary = {}
    for v, (method_name, (op, use_ls, mutate)) in enumerate(VERSIONS.items()):
        rng = np.random.default_rng(200 + v)
        summary[method_name] = run(lambda: hea(D, costs, RECOMBINE[op], REPAIR[name], use_ls,
                                               time_limit, rng, mutate), n)
        r = summary[method_name]
        print(f"{name} {method_name}: min={r['min']} max={r['max']} avg={r['avg']:.1f} "
              f"time={r['time_avg']:.2f}s ({r['time_min']:.2f}-{r['time_max']:.2f}) "
              f"iterations={r['iterations_avg']:.1f} accepted={r['accepted_avg']:.1f} "
              f"mutations={r['mutations_avg']:.1f}", flush=True)
        print("best path:", r["best_path"], flush=True)

    # previous methods: labs 1-7 (summary tables only)
    previous = dict(lab7["previous"])
    previous.update(lab7["methods"])

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump({"time_limit": time_limit, "methods": summary, "previous": previous}, f, indent=1)

    # best solution of each version, one plot per version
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
