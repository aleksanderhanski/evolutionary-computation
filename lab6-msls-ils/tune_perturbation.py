import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "lab1-greedy-heuristics"))
sys.path.append(str(ROOT / "lab5-move-evaluations"))

import numpy as np

from helpers import DATA_DIR, load_data, distance_matrix, objective
from msls_ils import ils

# preliminary experiment: strength of the perturbation (number of node exchanges after the
# double bridge), 2 runs of ILS for each value, with roughly the MSLS running time as the limit
TIME_LIMIT = 24  # [s], close to the average running time of MSLS (23.6 s on TSPA, 23.8 s on TSPB)
N_EXCHANGES = [0, 2, 4, 8, 12, 16, 24]

if __name__ == "__main__":
    for name in ["TSPA", "TSPB"]:
        df = load_data(DATA_DIR / f"{name}.csv")
        D = distance_matrix(df)
        costs = df["cost"].to_numpy(dtype=np.int64)
        for r in N_EXCHANGES:
            values, runs = [], []
            for seed in range(2):
                path, st = ils(D, costs, TIME_LIMIT, np.random.default_rng(seed), n_exchanges=r)
                values.append(objective(D, costs, path))
                runs.append(st["ls_runs"])
            print(f"{name} n_exchanges={r}: objective {values}, LS runs {runs}", flush=True)
