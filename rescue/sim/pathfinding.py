"""A* on a 4-connected grid. Movement is done by code, not by the LLM."""

from __future__ import annotations

import heapq
from typing import Callable


def astar(
    start: tuple[int, int],
    goal: tuple[int, int],
    size: int,
    passable: Callable[[tuple[int, int]], bool],
) -> list[tuple[int, int]] | None:
    """Return the path from start to goal (both included), or None."""
    if start == goal:
        return [start]
    if not passable(goal):
        return None

    def h(p):
        return abs(p[0] - goal[0]) + abs(p[1] - goal[1])

    open_heap = [(h(start), 0, start)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    g = {start: 0}
    while open_heap:
        _, cost, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        if cost > g[cur]:
            continue
        x, y = cur
        for nxt in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                continue
            if nxt != goal and not passable(nxt):
                continue
            nc = cost + 1
            if nc < g.get(nxt, 1 << 30):
                g[nxt] = nc
                came[nxt] = cur
                heapq.heappush(open_heap, (nc + h(nxt), nc, nxt))
    return None
