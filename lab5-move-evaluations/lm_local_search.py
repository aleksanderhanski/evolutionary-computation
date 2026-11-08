import heapq
from itertools import count

# A saved move is described by nodes and edges, not by positions in the path:
# positions change after every applied move, the nodes of an edge do not.
INTER = 0  # (INTER, p, u, nx, v): selected u is replaced by not selected v,
           # edges p-u and u-nx are removed, p-v and v-nx are added
INTRA = 1  # (INTRA, a, na, b, nb): two-edges exchange, edges a->na and b->nb are removed,
           # a-b and na-nb are added (the directions are the ones the move was evaluated for)

# result of checking a saved move against the current solution
REMOVE = 0  # a removed edge (or the entering node) is no longer valid: drop the move from LM
KEEP = 1    # both edges exist, but in different relative directions: not applicable now
APPLY = 2   # applicable: the saved delta is the current delta


def direction(path, pos, x, y):
    # +1 if the edge x->y is in the cycle in this direction, -1 if it is there as y->x,
    # 0 if there is no edge x-y in the solution
    i = pos[x]
    if i < 0 or pos[y] < 0:
        return 0
    k = len(path)
    if path[(i + 1) % k] == y:
        return 1
    if path[i - 1] == y:
        return -1
    return 0


def check_move(path, pos, move):
    if move[0] == INTER:
        _, p, u, nx, v = move
        i = pos[u]
        if i < 0 or pos[v] >= 0:  # u already left the solution or v already entered it
            return REMOVE
        k = len(path)
        prev, nxt = path[i - 1], path[(i + 1) % k]
        # both removed edges contain u, so they always have the same relative direction:
        # p->u->nx and nx->u->p are the same move
        if (prev == p and nxt == nx) or (prev == nx and nxt == p):
            return APPLY
        return REMOVE

    _, a, na, b, nb = move
    da = direction(path, pos, a, na)
    db = direction(path, pos, b, nb)
    if da == 0 or db == 0:  # at least one of the removed edges no longer exists
        return REMOVE
    if da == db:  # same relative direction (both as saved or both reversed)
        return APPLY
    return KEEP


def apply_move(path, pos, free, move):
    # pos[node] = position of the node in path, -1 if not selected
    if move[0] == INTER:
        _, p, u, nx, v = move
        i = pos[u]
        path[i] = v
        pos[v], pos[u] = i, -1
        free[free.index(v)] = u
        return

    _, a, na, b, nb = move
    if direction(path, pos, a, na) == 1:  # edges a->na and b->nb
        i, j = pos[a], pos[b]
    else:  # both reversed: edges na->a and nb->b
        i, j = pos[na], pos[nb]
    if i > j:
        i, j = j, i
    # edges (path[i], path[i+1]) and (path[j], path[j+1]) are exchanged:
    # the part between them is reversed
    path[i + 1:j + 1] = path[i + 1:j + 1][::-1]
    for t in range(i + 1, j + 1):
        pos[path[t]] = t


def evaluate_all(D, costs, path, free, LM, order):
    # all moves applicable to the solution, and the two-edges exchanges also with relatively
    # inverted edges; improving ones are added to LM
    # returns (number of evaluated moves, number of added moves that are applicable now)
    k = len(path)
    evaluated = applicable = 0

    # inter-route: every selected u (with neighbors p, nx) replaced by every not selected v
    for i in range(k):
        p, u, nx = path[i - 1], path[i], path[(i + 1) % k]
        Dp, Dnx = D[p], D[nx]
        removed = costs[u] + Dp[u] + Dnx[u]
        for v in free:
            delta = costs[v] + Dp[v] + Dnx[v] - removed
            if delta < 0:
                heapq.heappush(LM, (delta, next(order), (INTER, p, u, nx, v)))
                applicable += 1
        evaluated += len(free)

    # two-edges exchange of a->na (position i) and b->nb (position j), in both relative directions:
    #   (a, na, b, nb): adds a-b and na-nb, applicable now
    #   (a, na, nb, b): adds a-nb and na-b, applicable after one of the two edges is reversed
    for i in range(k):
        a, na = path[i], path[(i + 1) % k]
        Da, Dna = D[a], D[na]
        d_a = Da[na]
        for j in range(i + 2, k):
            if i == 0 and j == k - 1:  # neighboring edges
                continue
            b, nb = path[j], path[(j + 1) % k]
            removed = d_a + D[b][nb]
            delta = Da[b] + Dna[nb] - removed
            if delta < 0:
                heapq.heappush(LM, (delta, next(order), (INTRA, a, na, b, nb)))
                applicable += 1
            delta = Da[nb] + Dna[b] - removed
            if delta < 0:
                heapq.heappush(LM, (delta, next(order), (INTRA, a, na, nb, b)))
            evaluated += 2

    return evaluated, applicable


def lm_steepest(D, costs, path):
    # steepest local search (inter-route node exchange + two-edges exchange) with a list LM of
    # improving moves from previous iterations, ordered from the best to the worst:
    # moves are taken from LM while it has an applicable one, the whole neighborhood is
    # evaluated again only when it has none

    D, costs = D.tolist(), costs.tolist()  # plain lists are much faster to index one by one
    n, path = len(D), list(path)
    pos = [-1] * n
    for i, u in enumerate(path):
        pos[u] = i
    free = [v for v in range(n) if pos[v] < 0]

    LM = []          # heap of (delta, insertion number, move): the best (most negative) on top
    order = count()  # ties are broken by the insertion order
    iterations = checked = 0

    evaluated, applicable = evaluate_all(D, costs, path, free, LM, order)
    full_evaluations = 1

    while applicable > 0:
        # browse LM from the best move until an applicable one is found
        move, kept = None, []
        while LM:
            entry = heapq.heappop(LM)
            checked += 1
            status = check_move(path, pos, entry[2])
            if status == APPLY:
                move = entry[2]
                break
            if status == KEEP:
                kept.append(entry)
        for entry in kept:  # moves that may become applicable later stay in LM
            heapq.heappush(LM, entry)

        if move is not None:
            apply_move(path, pos, free, move)
            iterations += 1
        else:
            # no applicable move in LM: evaluate all moves of the current solution.
            # LM now holds only moves whose edges exist in different relative directions,
            # and the full evaluation adds each of them again, so LM is emptied first
            # (otherwise every such move would be in LM many times)
            LM.clear()
            e, applicable = evaluate_all(D, costs, path, free, LM, order)
            evaluated += e
            full_evaluations += 1
            # no applicable improving move in the whole neighborhood: local optimum

    return path, {"iterations": iterations, "evaluated": evaluated, "checked": checked,
                  "full_evaluations": full_evaluations}
