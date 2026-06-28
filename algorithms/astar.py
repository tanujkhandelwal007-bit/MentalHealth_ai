import heapq

# Graph
graph = {
    "Math": [("Statistics", 2), ("Linear Algebra", 3)],
    "Statistics": [("Machine Learning", 4)],
    "Linear Algebra": [("Machine Learning", 2)],
    "Machine Learning": []
}

# Heuristic values
heuristic = {
    "Math": 5,
    "Statistics": 3,
    "Linear Algebra": 2,
    "Machine Learning": 0
}

def astar(start, goal):

    open_list = []
    heapq.heappush(open_list, (0, start))

    g_cost = {start: 0}
    parent = {start: None}

    while open_list:

        current = heapq.heappop(open_list)[1]

        if current == goal:
            path = []
            while current:
                path.append(current)
                current = parent[current]
            return path[::-1]

        for neighbor, cost in graph[current]:

            new_cost = g_cost[current] + cost

            if neighbor not in g_cost or new_cost < g_cost[neighbor]:

                g_cost[neighbor] = new_cost
                f_cost = new_cost + heuristic[neighbor]

                heapq.heappush(open_list, (f_cost, neighbor))

                parent[neighbor] = current

    return None


path = astar("Math", "Machine Learning")

print("Best Learning Path:", path)