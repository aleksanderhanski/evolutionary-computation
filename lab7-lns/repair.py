import math

# The repair operators are the best greedy heuristics of Lab 2 (greedy cycle with the weighted
# 2-regret criterion for TSPA, nearest neighbor (any position) with the weighted criterion for TSPB),
# continued from a given partial solution instead of from a single start node.
#
# The algorithm is exactly the one of lab2-greedy-regret-heuristics (the same deltas, the same choice
# of the node and of the place, the same tie-breaking), so called with path = [start] they give exactly
# the solutions of Lab 2. The code is written in the same way as the local search (Labs 3 and 5): plain
# Python lists and one function call per evaluated insertion, without numpy arrays, so that the repair is
# not made faster by vectorized code than the local search it is compared and combined with.


def insert_delta(D, costs, a, b, v):
    # node v inserted between a and b: edge a-b replaced by a-v-b, plus the cost of v
    return D[a][v] + D[v][b] - D[a][b] + costs[v]


def end_delta(D, costs, a, v):
    # node v attached to the end a of an open path: one new edge a-v, plus the cost of v
    return D[a][v] + costs[v]


def best_two(deltas):
    # the smallest delta with its first position (as argmin), and the second smallest
    # (equal to the smallest if it occurs twice, as the second element of the sorted deltas)
    d1 = d2 = math.inf
    p1 = None
    for p, d in enumerate(deltas):
        if d < d1:
            d1, d2, p1 = d, d1, p
        elif d < d2:
            d2 = d
    return d1, d2, p1


def weighted_regret_insertion(D, costs, path, place_deltas, w_regret, w_best):
    # repeatedly inserts the not selected node with the highest w_regret * regret - w_best * best_delta
    # at its best place, until the solution has k nodes; place_deltas(path, v) gives the deltas of all
    # places of v in path
    n = len(D)
    k = math.ceil(n / 2)
    path = list(path)

    while len(path) < k:
        selected = set(path)
        best = None  # (score, best delta, node, place) of the chosen node
        for v in range(n):  # in increasing order, ties go to the smaller node as in Lab 2
            if v in selected:
                continue
            d1, d2, p1 = best_two(place_deltas(path, v))
            if d2 == math.inf:  # a single place to insert, so nothing to regret
                d2 = d1
            score = w_regret * (d2 - d1) - w_best * d1
            # highest score, ties go to the smaller best delta
            if best is None or score > best[0] or (score == best[0] and d1 < best[1]):
                best = (score, d1, v, p1)
        _, _, v, p = best
        path.insert(p, v)

    return path


def greedy_cycle_weighted_repair(D, costs, path, w_regret=1, w_best=1) -> list[int]:
    # the path is treated as a cycle all the time, so the closing edge counts too:
    # place p is between path[p - 1] and path[p] (p = 0 is the closing edge last -> first)
    D, costs = D.tolist(), costs.tolist()  # plain lists are much faster to index one by one

    def place_deltas(path, v):
        return [insert_delta(D, costs, path[p - 1], path[p], v) for p in range(len(path))]

    return weighted_regret_insertion(D, costs, path, place_deltas, w_regret, w_best)


def nn_any_position_weighted_repair(D, costs, path, w_regret=1, w_best=1) -> list[int]:
    # the path is open while building, the closing edge only appears at the end:
    # place 0 is before path[0], place len(path) after the last node, place p between path[p - 1]
    # and path[p]
    D, costs = D.tolist(), costs.tolist()  # plain lists are much faster to index one by one

    def place_deltas(path, v):
        deltas = [end_delta(D, costs, path[0], v)]
        deltas += [insert_delta(D, costs, path[p - 1], path[p], v) for p in range(1, len(path))]
        deltas.append(end_delta(D, costs, path[-1], v))
        return deltas

    return weighted_regret_insertion(D, costs, path, place_deltas, w_regret, w_best)
