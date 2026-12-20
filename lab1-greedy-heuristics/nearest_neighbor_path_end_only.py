import math


def nearest_neighbor_path_end_only(D, costs, start: int) -> list[int]:
    # finding nearest neighbor only for the last node in the path
    # plain Python lists and loops, every node is evaluated one by one

    D, costs = D.tolist(), costs.tolist()  # plain lists are much faster to index one by one
    n = len(D)
    k = math.ceil(n / 2)

    visited = [False] * n
    visited[start] = True
    path = [start]
    curr_node = start

    while len(path) < k:
        # cost of going to each node = edge length + that node's cost
        # the first node with the smallest cost wins
        best_cost, next_node = math.inf, None
        for v in range(n):
            if not visited[v]:
                step_cost = D[curr_node][v] + costs[v]
                if step_cost < best_cost:
                    best_cost, next_node = step_cost, v

        visited[next_node] = True
        path.append(next_node)
        curr_node = next_node

    return path
