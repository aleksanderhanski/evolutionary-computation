import time

from helpers import objective
from random_solution import random_solution
from lm_local_search import lm_steepest
# repair: the best greedy heuristics of Lab 2, continued from the partial solution
from greedy_cycle_regret import greedy_cycle_weighted_insertion
from nearest_neighbor_any_position_regret import nn_any_position_weighted_insertion


def remove_positions(path, removed):
    # removes the nodes at the given positions, keeps the order of the other nodes
    # returns the remaining nodes and the gaps: g is a gap if at least one node was removed
    # between remaining[g - 1] and remaining[g] (g = 0: between the last and the first node)
    remaining, gaps, pending = [], set(), False
    for i, v in enumerate(path):
        if i in removed:
            pending = True
        else:
            if pending:
                gaps.add(len(remaining))
                pending = False
            remaining.append(v)
    if pending:  # removed nodes at the end of the list: the gap closes the cycle
        gaps.add(0)
    return remaining, sorted(gaps)


def destroy_random_nodes(path, rng, n_remove):
    # n_remove nodes at random positions
    removed = set(rng.choice(len(path), size=n_remove, replace=False).tolist())
    return remove_positions(path, removed)


def destroy_subpath(path, rng, n_remove):
    # one subpath of n_remove consecutive nodes of the cycle, starting at a random position
    k = len(path)
    start = int(rng.integers(k))
    removed = {(start + t) % k for t in range(n_remove)}
    return remove_positions(path, removed)


def destroy_subpaths(path, rng, n_remove):
    # 3-5 subpaths with n_remove nodes in total, at random places of the cycle
    k = len(path)
    m = int(rng.integers(3, 6))
    # random lengths >= 1 that sum to n_remove: m - 1 different cut points of 1 .. n_remove - 1
    cuts = sorted(rng.choice(range(1, n_remove), size=m - 1, replace=False).tolist())
    lengths = [b - a for a, b in zip([0] + cuts, cuts + [n_remove])]
    # every subpath starts right after a different kept node, so two subpaths never touch
    # and form one longer subpath
    n_kept = k - n_remove
    after = sorted(rng.choice(n_kept, size=m, replace=False).tolist())
    is_removed = []
    for j in range(n_kept):
        is_removed.append(False)
        if j in after:
            is_removed += [True] * lengths[after.index(j)]
    # the whole pattern is shifted by a random offset along the cycle
    offset = int(rng.integers(k))
    removed = {i for i in range(k) if is_removed[(i + offset) % k]}
    return remove_positions(path, removed)


DESTROY = {
    "random_nodes": destroy_random_nodes,
    "subpath": destroy_subpath,
    "subpaths": destroy_subpaths,
}


def repair_greedy_cycle(D, costs, remaining, gaps, rng):
    # greedy cycle: the remaining nodes stay a cycle, the gaps need no special treatment
    return greedy_cycle_weighted_insertion(D, costs, remaining)


def repair_nearest_neighbor(D, costs, remaining, gaps, rng):
    # nearest neighbor works on an open path: the cycle is broken at one of the gaps (a place where
    # nodes were removed) chosen at random, the path starts right after it and ends right before it
    g = gaps[int(rng.integers(len(gaps)))]
    return nn_any_position_weighted_insertion(D, costs, remaining[g:] + remaining[:g])


def lns(D, costs, destroy, repair, use_ls, time_limit, rng, n_remove):
    # large neighborhood search: destroy and repair the current solution (and improve it with
    # local search if use_ls), keep the result if it is better, until the time limit [s]
    t_end = time.perf_counter() + time_limit

    # local search is always applied to the random starting solution
    x, _ = lm_steepest(D, costs, random_solution(D, costs, rng))
    fx = objective(D, costs, x)
    iterations = 0

    while time.perf_counter() < t_end:
        remaining, gaps = destroy(x, rng, n_remove)
        y = repair(D, costs, remaining, gaps, rng)
        if use_ls:
            y, _ = lm_steepest(D, costs, y)
        fy = objective(D, costs, y)
        iterations += 1
        if fy < fx:
            x, fx = y, fy

    return x, {"iterations": iterations}
