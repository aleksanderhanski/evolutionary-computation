import json
import sys
import time
from pathlib import Path

import numpy as np

# Measures again the running times of the previous methods shown in the summary tables (labs 2-5),
# all in one run on the same machine as MSLS and ILS, so that all times in the tables are comparable.
# The greedy heuristics of Lab 2 are timed in the plain Python version (lab7-lns/repair.py, the same
# solutions as the numpy code of Lab 2), so every method evaluates moves / insertions one by one.
# The starting solutions and the random choices are the same as in labs 3-5, so the solutions are the
# same as before; this is checked against the stored results, and only the times are replaced.
# Output: results/previous_times_{name}.json, used by main.py, and the times in results/{name}.json.
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "lab1-greedy-heuristics"))
sys.path.append(str(ROOT / "lab3-local-search"))
sys.path.append(str(ROOT / "lab4-candidate-moves"))
sys.path.append(str(ROOT / "lab5-move-evaluations"))
sys.path.append(str(ROOT / "lab7-lns"))

from helpers import DATA_DIR, load_data, distance_matrix, objective, check_solution
from random_solution import random_solution
from local_search import steepest, greedy
from candidate_local_search import candidate_lists, steepest_candidates
from lm_local_search import lm_steepest
from repair import greedy_cycle_weighted_repair, nn_any_position_weighted_repair

RESULTS_DIR = Path(__file__).resolve().parent / "results"
N_CAND = 10


def greedy_cycle_weighted(D, costs, start):
    return greedy_cycle_weighted_repair(D, costs, [start])


def nn_any_position_weighted(D, costs, start):
    return nn_any_position_weighted_repair(D, costs, [start])


BEST_GREEDY = {"TSPA": greedy_cycle_weighted, "TSPB": nn_any_position_weighted}


def run(method, inputs):
    # one solution per input, only the call of the method is timed (as in labs 2-5)
    values, times = [], []
    for x in inputs:
        t0 = time.perf_counter()
        path = method(x)
        times.append(time.perf_counter() - t0)
        if isinstance(path, tuple):  # local search returns (path, stats)
            path = path[0]
        check_solution(path, n)
        values.append(objective(D, costs, path))
    times_ms = 1000 * np.array(times)
    return {"min": min(values), "max": max(values), "avg": float(np.mean(values)),
            "time_min": float(times_ms.min()), "time_max": float(times_ms.max()),
            "time_avg": float(times_ms.mean())}


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "TSPA"
    df = load_data(DATA_DIR / f"{name}.csv")
    D = distance_matrix(df)
    costs = df["cost"].to_numpy(dtype=np.int64)
    n = len(D)

    # the same 200 random starting solutions as in labs 1 and 3-5 (seed 42), and the same
    # 200 greedy starting solutions as in labs 3-4 (best greedy heuristic from every start node)
    start_rng = np.random.default_rng(42)
    starts = {"random": [random_solution(D, costs, start_rng) for _ in range(n)],
              "greedy": [BEST_GREEDY[name](D, costs, start) for start in range(n)]}
    cand = candidate_lists(D, costs, N_CAND)
    # greedy local search draws from one generator in the order of Lab 3 (seed 123), so the
    # untimed greedy LS with the two-nodes exchange is run too, to keep the same random choices
    ls_rng = np.random.default_rng(123)

    timed = {}
    timed["greedy_cycle_weighted"] = run(lambda s: greedy_cycle_weighted(D, costs, s), range(n))
    timed["nn_any_position_weighted"] = run(lambda s: nn_any_position_weighted(D, costs, s), range(n))
    timed["ls_steepest_edges_random"] = run(lambda p: steepest(D, costs, p, "edges"), starts["random"])
    run(lambda p: greedy(D, costs, p, "nodes", ls_rng), starts["random"])
    timed["ls_greedy_edges_random"] = run(lambda p: greedy(D, costs, p, "edges", ls_rng), starts["random"])
    run(lambda p: greedy(D, costs, p, "nodes", ls_rng), starts["greedy"])
    timed["ls_steepest_edges_greedy"] = run(lambda p: steepest(D, costs, p, "edges"), starts["greedy"])
    timed["ls_greedy_edges_greedy"] = run(lambda p: greedy(D, costs, p, "edges", ls_rng), starts["greedy"])
    timed["ls_steepest_candidates_random"] = run(lambda p: steepest_candidates(D, costs, p, cand),
                                                 starts["random"])
    timed["ls_steepest_candidates_greedy"] = run(lambda p: steepest_candidates(D, costs, p, cand),
                                                 starts["greedy"])
    timed["ls_steepest_lm_random"] = run(lambda p: lm_steepest(D, costs, p), starts["random"])

    with open(RESULTS_DIR / f"{name}.json") as f:
        results = json.load(f)
    times = {}
    for method_name, r in timed.items():
        old = results["previous"][method_name]
        # the same solutions as before, only the times are new
        assert (r["min"], r["max"]) == (old["min"], old["max"]) and abs(r["avg"] - old["avg"]) < 1e-6, \
            (method_name, r, old)
        times[method_name] = {key: r[key] for key in ["time_min", "time_max", "time_avg"]}
        old.update(times[method_name])
        print(f"{name} {method_name}: avg={r['avg']:.1f} time={r['time_avg']:.2f}ms "
              f"({r['time_min']:.2f}-{r['time_max']:.2f})", flush=True)

    with open(RESULTS_DIR / f"previous_times_{name}.json", "w") as f:
        json.dump(times, f, indent=1)
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump(results, f, indent=1)
