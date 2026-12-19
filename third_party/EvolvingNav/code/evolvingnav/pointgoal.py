from __future__ import annotations

import heapq
import math
from collections import Counter

TURN = math.pi / 6
GRID = 0.2


def xy(radius, angle):
    return radius * complex(math.cos(angle), math.sin(angle))


def cell(p):
    return round(p.real / GRID), round(p.imag / GRID)


def waypoint(pos, blocked, visits):
    start = cell(pos)
    queue = [(0, 0, start)]
    cost = {start: 0}
    back = {}
    while queue:
        _, g, k = heapq.heappop(queue)
        if g > cost[k]:
            continue
        if k == (0, 0):
            path = []
            while k != start:
                path.append(k)
                k = back[k]
            return complex(*path[-min(3, len(path))]) * GRID if path else 0j
        x, y = k
        for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]:
            n = (x + dx, y + dy)
            dist = g + math.hypot(dx, dy) + min(100, blocked[n] * 25) + min(6, visits[n] * 1.2)
            if dist < cost.get(n, math.inf):
                cost[n] = dist
                back[n] = k
                heapq.heappush(queue, (dist + 1.08 * math.hypot(*n), dist, n))
    raise RuntimeError("no route")


class PointGoal:
    def __init__(self):
        self.yaw = 0
        self.expected = None
        self.blocked = Counter()
        self.visits = Counter()

    def step(self, pointgoal):
        distance, bearing = pointgoal
        if distance < 0.19:
            return "S"
        pos = -xy(distance, self.yaw + bearing)
        if self.expected is not None:
            miss = self.expected - pos
            if abs(miss) > 0.075:
                wall = pos + miss / abs(miss) * 0.22
                for offset in (-0.18, -0.09, 0, 0.09, 0.18):
                    self.blocked[cell(wall + offset * 1j * miss / abs(miss))] += 1
        self.visits[cell(pos)] += 1
        target = waypoint(pos, self.blocked, self.visits) if distance > 0.4 else 0j

        def rank(t):
            nxt = pos + xy(0.25, self.yaw + t * TURN)
            return (
                abs(nxt - target)
                + 0.006 * abs(t)
                + 0.32 * min(self.blocked[cell(nxt)], 4)
                + 0.06 * min(self.visits[cell(nxt)], 8)
            )

        turn = min(range(-5, 7), key=rank)
        self.yaw += turn * TURN
        self.expected = pos + xy(0.25, self.yaw)
        return ("L" if turn > 0 else "R") * abs(turn) + "F"
