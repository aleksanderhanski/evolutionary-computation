import time

from helpers import objective
from random_solution import random_solution
from lm_local_search import lm_steepest
# Lab 7: removing nodes from a solution (with the gaps it leaves) and the repair operators of LNS
from lns import remove_positions, destroy_subpaths

N_MUTATE = 30  # nodes removed by the mutation, as in LNS (Lab 7)

POP_SIZE = 20


def edge_set(path):
    # undirected edges of the cycle: two solutions are the same solution (a copy) if they have
    # the same set of edges, whatever the first node and the direction of the list
    k = len(path)
    return frozenset((min(path[i], path[(i + 1) % k]), max(path[i], path[(i + 1) % k]))
                     for i in range(k))


def recombine_common(D, costs, p1, p2, rng, repair):
    # Operator 1: the offspring keeps all common nodes and edges of the parents, the rest is random
    k = len(p1)
    n = len(D)
    common_nodes = set(p1) & set(p2)
    common_edges = edge_set(p1) & edge_set(p2)

    # common subpaths: the cycle of p1 is cut at every edge that is not common, the parts made of
    # common nodes are kept (a node that is not common cannot have a common edge, so it is always
    # a part of its own and is dropped); a common node without common edges is a one-node subpath
    cut = next(i for i in range(k)
               if (min(p1[i], p1[(i + 1) % k]), max(p1[i], p1[(i + 1) % k])) not in common_edges)
    p1 = p1[cut + 1:] + p1[:cut + 1]  # the list now ends with a cut, no subpath goes over its end
    subpaths, current = [], []
    for i, v in enumerate(p1):
        current.append(v)
        nxt = p1[(i + 1) % k]
        if (min(v, nxt), max(v, nxt)) not in common_edges:
            if v in common_nodes:
                subpaths.append(current)
            current = []

    # random nodes (not common) are added as one-node subpaths until k nodes are selected
    others = [v for v in range(n) if v not in common_nodes]
    for v in rng.choice(others, size=k - len(common_nodes), replace=False).tolist():
        subpaths.append([v])

    # the subpaths are connected in random order, each one entered from a random end
    child = []
    for j in rng.permutation(len(subpaths)).tolist():
        s = subpaths[j]
        child += s[::-1] if rng.random() < 0.5 else s
    return child


def recombine_repair(D, costs, p1, p2, rng, repair):
    # Operator 2: p1 (the parents are drawn in random order, so a random parent) without the nodes
    # that are not in p2, repaired with the greedy heuristic of LNS (Lab 7)
    in_p2 = set(p2)
    removed = {i for i, v in enumerate(p1) if v not in in_p2}
    remaining, gaps = remove_positions(p1, removed)
    if not gaps:  # the parents select the same nodes: nothing to repair
        return remaining
    return repair(D, costs, remaining, gaps, rng)


RECOMBINE = {
    "op1": recombine_common,
    "op2": recombine_repair,
}


def hea(D, costs, recombine, repair, use_ls, time_limit, rng, mutate=True):
    # steady state hybrid evolutionary algorithm with an elite population of POP_SIZE different
    # local optima, until the time limit [s]
    t_end = time.perf_counter() + time_limit

    # initial population: random solutions improved by local search (always), without copies
    population = []  # (objective, path, set of edges)
    while len(population) < POP_SIZE:
        x, _ = lm_steepest(D, costs, random_solution(D, costs, rng))
        ex = edge_set(x)
        if all(ex != e for _, _, e in population):
            population.append((objective(D, costs, x), x, ex))

    iterations = accepted = copies = mutations = 0
    while time.perf_counter() < t_end:
        # two different parents, drawn with uniform probability
        i, j = rng.choice(POP_SIZE, size=2, replace=False).tolist()
        y = recombine(D, costs, population[i][1], population[j][1], rng, repair)
        if use_ls:
            y, _ = lm_steepest(D, costs, y)
        ey = edge_set(y)
        iterations += 1

        # diversification: an offspring that is a copy of a solution in the population is mutated
        # with one destroy and repair step of LNS (Lab 7), followed by local search if it is used
        if mutate and any(ey == e for _, _, e in population):
            mutations += 1
            remaining, gaps = destroy_subpaths(y, rng, N_MUTATE)
            y = repair(D, costs, remaining, gaps, rng)
            if use_ls:
                y, _ = lm_steepest(D, costs, y)
            ey = edge_set(y)
        fy = objective(D, costs, y)

        # the offspring replaces the worst solution if it is better and is not a copy
        worst = max(range(POP_SIZE), key=lambda t: population[t][0])
        if fy < population[worst][0]:
            if any(ey == e for _, _, e in population):
                copies += 1
            else:
                population[worst] = (fy, y, ey)
                accepted += 1

    # diversity of the final population: objective range and the average number of common edges
    # of two different solutions
    values = [f for f, _, _ in population]
    common = [len(population[a][2] & population[b][2])
              for a in range(POP_SIZE) for b in range(a + 1, POP_SIZE)]
    fx, x, _ = min(population, key=lambda s: s[0])
    return x, {"iterations": iterations, "accepted": accepted, "copies": copies, "mutations": mutations,
               "final_range": max(values) - min(values), "final_common_edges": sum(common) / len(common)}
