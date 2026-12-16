import heapq
import numpy as np

_SQ2 = np.sqrt(2.0)
_MOVES = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, _SQ2), (1, -1, _SQ2), (-1, 1, _SQ2), (-1, -1, _SQ2)]

def astar(nav, start_xy, goal_xy):
    s = nav.nearest_free(start_xy); g = nav.nearest_free(goal_xy)
    if s is None or g is None:
        return None
    sx, sy = (int(v) for v in nav.to_cell(s)); gx, gy = (int(v) for v in nav.to_cell(g))
    trav = nav.trav
    def h(x, y):
        dx, dy = abs(x - gx), abs(y - gy)
        return (dx + dy) + (_SQ2 - 2) * min(dx, dy)
    gcost = {(sx, sy): 0.0}
    parent = {}
    heap = [(h(sx, sy), 0.0, sx, sy)]
    closed = set()
    while heap:
        _, gc, x, y = heapq.heappop(heap)
        if (x, y) in closed:
            continue
        closed.add((x, y))
        if (x, y) == (gx, gy):
            cells = [(x, y)]
            while cells[-1] in parent:
                cells.append(parent[cells[-1]])
            cells = np.array(cells[::-1])
            path = nav.to_world(cells[:, 0], cells[:, 1])
            return np.vstack([start_xy, path[1:-1], goal_xy]) if len(path) > 2 \
                else np.vstack([start_xy, goal_xy])
        for dx, dy, c in _MOVES:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < nav.nx and 0 <= ny < nav.ny) or not trav[ny, nx]:
                continue
            if dx and dy and not (trav[y, nx] and trav[ny, x]):   # no corner cutting
                continue
            ng = gc + c
            if ng < gcost.get((nx, ny), np.inf):
                gcost[(nx, ny)] = ng
                parent[(nx, ny)] = (x, y)
                heapq.heappush(heap, (ng + h(nx, ny), ng, nx, ny))
    return None

def cost_to_go(nav, start_xy):
    dist = np.full(nav.trav.shape, np.inf) # uses Dijkstra to calculate the distances to the other cells
    s = nav.nearest_free(start_xy)
    if s is None:
        return dist
    sx, sy = (int(v) for v in nav.to_cell(s))
    dist[sy, sx] = 0.0
    heap = [(0.0, sx, sy)]
    trav = nav.trav
    while heap:
        d, x, y = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        for dx, dy, c in _MOVES:
            nx, ny = x + dx, y + dy
            if 0 <= nx < nav.nx and 0 <= ny < nav.ny and trav[ny, nx]:
                nd = d + c
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    heapq.heappush(heap, (nd, nx, ny))
    return dist * nav.res
