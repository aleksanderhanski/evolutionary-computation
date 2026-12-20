import math


def nearest_neighbor_any_position(D, costs, start: int) -> list[int]:
    # the path is open while building, the closing edge only appears at the end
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

        for i in range(len(path) + 1):
            for v in range(n):
                if visited[v]:
                    continue
                if i == 0:
                    delta = D[path[0]][v] + costs[v]
                elif i == len(path):
                    delta = D[path[-1]][v] + costs[v]
                else:
                    # between a and b, edge a-b replaced by a-node-b
                    a, b = path[i - 1], path[i]
                    delta = D[a][v] + D[b][v] - D[a][b] + costs[v]

                if delta < best_delta:
                    best_delta, best_node, best_position = delta, v, i

        visited[best_node] = True
        path.insert(best_position, best_node)

    return path
