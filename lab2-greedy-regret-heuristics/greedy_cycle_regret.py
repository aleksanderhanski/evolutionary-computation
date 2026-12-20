import math


def best_two(deltas):
    # the smallest delta with its first position, and the second smallest
    # (equal to the smallest if it occurs twice)
    d1 = d2 = math.inf
    p1 = None
    for p, d in enumerate(deltas):
        if d < d1:
            d1, d2, p1 = d, d1, p
        elif d < d2:
            d2 = d
    return d1, d2, p1


def greedy_cycle_weighted_insertion(D, costs, path, w_regret=1, w_best=1) -> list[int]:
    # continues from the given (partial) solution until it has k nodes
    # (also used as the repair operator of LNS in Lab 7)
    # the path is treated as a cycle all the time, so the closing edge counts too
    # picks the node with the highest w_regret * regret - w_best * best_delta
    # and inserts it at its best position
    # plain Python lists and loops, every insertion is evaluated one by one

    D, costs = D.tolist(), costs.tolist()  # plain lists are much faster to index one by one
    n = len(D)
    k = math.ceil(n / 2)
    path = list(path)

    while len(path) < k:
        selected = set(path)
        best = None  # (score, best delta, node, position) of the chosen node
        for v in range(n):  # in increasing order, so ties go to the smaller node
            if v in selected:
                continue
            # deltas[p] = change of the objective after inserting v between path[p - 1] and path[p]
            # (p = 0 is the closing edge last -> first)
            deltas = []
            for p in range(len(path)):
                a, b = path[p - 1], path[p]
                deltas.append(D[a][v] + D[v][b] - D[a][b] + costs[v])

            d1, d2, p1 = best_two(deltas)
            if d2 == math.inf:  # a one-node cycle has a single place to insert, so nothing to regret
                d2 = d1
            score = w_regret * (d2 - d1) - w_best * d1
            # highest score, ties (e.g. the first step, where all regrets are 0) go to the smaller delta
            if best is None or score > best[0] or (score == best[0] and d1 < best[1]):
                best = (score, d1, v, p1)

        _, _, v, p = best
        path.insert(p, v)

    return path


def greedy_cycle_weighted(D, costs, start: int, w_regret=1, w_best=1) -> list[int]:
    # the whole solution is built from a single start node
    return greedy_cycle_weighted_insertion(D, costs, [start], w_regret, w_best)


def greedy_cycle_regret(D, costs, start: int) -> list[int]:
    # pure 2-regret: the best delta itself is ignored
    return greedy_cycle_weighted(D, costs, start, w_regret=1, w_best=0)
