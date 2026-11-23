import math
import time

from helpers import objective
from random_solution import random_solution
from lm_local_search import lm_steepest


def msls(D, costs, n_starts, rng):
    # multiple start local search: steepest local search from n_starts random solutions,
    # the result is the best local optimum found
    best_value, best_path = math.inf, None
    for _ in range(n_starts):
        path, _ = lm_steepest(D, costs, random_solution(D, costs, rng))
        value = objective(D, costs, path)
        if value < best_value:
            best_value, best_path = value, path
    return best_path, {"ls_runs": n_starts}


def perturb(path, n, rng, n_exchanges=10):
    # 1) double bridge: the cycle S1 S2 S3 S4 is cut in 3 random places and reconnected as
    #    S1 S3 S2 S4, which changes 3 edges at once and cannot be undone by a single two-edges exchange
    # 2) n_exchanges random selected nodes are replaced by random not selected nodes
    k = len(path)
    p1, p2, p3 = sorted(rng.choice(range(1, k), size=3, replace=False))
    path = path[:p1] + path[p2:p3] + path[p1:p2] + path[p3:]

    selected = set(path)
    free = [v for v in range(n) if v not in selected]
    positions = rng.choice(k, size=n_exchanges, replace=False)
    new_nodes = rng.choice(free, size=n_exchanges, replace=False)
    for i, v in zip(positions, new_nodes):
        path[i] = int(v)
    return path


def ils(D, costs, time_limit, rng, n_exchanges=10):
    # iterated local search: perturb the current solution, improve it with local search,
    # and keep it if it is not worse than the current one, until the time limit [s]
    t_end = time.perf_counter() + time_limit
    n = len(D)

    path, _ = lm_steepest(D, costs, random_solution(D, costs, rng))
    value = objective(D, costs, path)
    ls_runs = 1

    while time.perf_counter() < t_end:
        new_path, _ = lm_steepest(D, costs, perturb(path, n, rng, n_exchanges))
        new_value = objective(D, costs, new_path)
        ls_runs += 1
        if new_value <= value:
            path, value = new_path, new_value

    return path, {"ls_runs": ls_runs}
