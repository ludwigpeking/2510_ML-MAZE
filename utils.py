# utils.py
from heapq import heappush, heappop
from config import GRID_SIZE, DIRECTIONS

def a_star(maze, start, end):
    """Run A* to find shortest path length. Return length or 'noValidPath'."""
    visited = set()
    queue = [(0, 0, start)]  # (f_score, g_score, pos)
    visited.add(start)
    
    def heuristic(pos):
        return abs(pos[0] - end[0]) + abs(pos[1] - end[1])  # Manhattan distance
    
    while queue:
        f_score, g_score, (x, y) = heappop(queue)
        if (x, y) == end:
            return g_score
        for dx, dy in DIRECTIONS:
            nx, ny = x + dx, y + dy
            if (0 <= nx < maze.shape[0] and 0 <= ny < maze.shape[0] and
                (nx, ny) not in visited and maze[nx, ny] != 1):
                visited.add((nx, ny))
                g_new = g_score + 1
                h_new = heuristic((nx, ny))
                f_new = g_new + h_new
                heappush(queue, (f_new, g_new, (nx, ny)))
    return "noValidPath"