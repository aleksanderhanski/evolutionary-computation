import math


def greedy_cycle(D, costs, start: int) -> list[int]:
    # the path is treated as a cycle all the time, so the closing edge counts too
    # plain Python lists and loops, every insertion is evaluated one by one

    D, costs = D.tolist(), costs.tolist()  # plain lists are much faster to index one by one
    n = len(D)
    k = math.ceil(n / 2)

    visited = [False] * n
    visited[start] = True
    path = [start]

    while len(path) < k:
        # the first (position, node) with the smallest delta wins
        best_delta, best_node, best_position = math.inf, None, None

        for i in range(len(path)):
            a, b = path[i], path[(i + 1) % len(path)]
            for v in range(n):
                if visited[v]:
                    continue
                delta = D[a][v] + D[b][v] - D[a][b] + costs[v]

                if delta < best_delta:
                    best_delta, best_node, best_position = delta, v, i + 1

        visited[best_node] = True
        path.insert(best_position, best_node)

    return path
