import json
import sys
from pathlib import Path

import numpy as np

# Additional analysis for the report: how much does one destroy + repair change a good solution?
# Starting points: the best solutions of the 6 LNS versions (results/{name}.json, so main.py must be run
# first), 10 destroy + repair (without local search) from each, for every destroy operator.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "lab1-greedy-heuristics"))
sys.path.append(str(ROOT / "lab2-greedy-regret-heuristics"))
sys.path.append(str(ROOT / "lab5-move-evaluations"))

from helpers import DATA_DIR, load_data, distance_matrix, objective
from lns import DESTROY, repair_greedy_cycle, repair_nearest_neighbor

LAB_DIR = Path(__file__).resolve().parent
REPAIR = {"TSPA": repair_greedy_cycle, "TSPB": repair_nearest_neighbor}
N_REMOVE = 30
N_REPEAT = 10


def edges(path):
    return {frozenset((path[i - 1], path[i])) for i in range(len(path))}


for name in ["TSPA", "TSPB"]:
    df = load_data(DATA_DIR / f"{name}.csv")
    D = distance_matrix(df)
    costs = df["cost"].to_numpy(dtype=np.int64)
    with open(LAB_DIR / "results" / f"{name}.json") as f:
        starts = [r["best_path"] for r in json.load(f)["methods"].values()]

    rng = np.random.default_rng(0)
    for destroy_name, destroy in DESTROY.items():
        reselected, kept_edges, change, improved = [], [], [], 0
        for x in starts:
            fx = objective(D, costs, x)
            for _ in range(N_REPEAT):
                remaining, gaps = destroy(x, rng, N_REMOVE)
                y = REPAIR[name](D, costs, remaining, gaps, rng)
                removed = set(x) - set(remaining)
                reselected.append(len(removed & set(y)) / N_REMOVE)  # removed nodes selected again
                kept_edges.append(len(edges(x) & edges(y)) / len(x))  # edges of x also in y
                fy = objective(D, costs, y)
                change.append(fy - fx)
                improved += fy < fx
        print(f"{name} {destroy_name}: removed nodes selected again {np.mean(reselected):.2f}, "
              f"edges kept {np.mean(kept_edges):.2f}, f(y) - f(x) avg {np.mean(change):.0f}, "
              f"improved {improved}/{len(change)}")
