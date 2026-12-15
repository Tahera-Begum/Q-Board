from collections import deque


def solve_classically(n, goal=None):
    """Shortest sequence of single-bit flips from 00..0 to `goal` (a bit string, Qiskit order).

    Returns the list of bit strings visited, start and goal included.
    """
    start = "0" * n
    goal = goal or "1" * n

    queue = deque([(start, [start])])
    visited = {start}

    while queue:
        state, path = queue.popleft()
        if state == goal:
            return path
        for i in range(n):
            nxt = state[:i] + ("1" if state[i] == "0" else "0") + state[i + 1:]
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))

    return [start]
