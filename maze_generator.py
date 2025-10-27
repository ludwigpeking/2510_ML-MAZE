import numpy as np
import os
import json
from config import GRID_SIZE, TRAIN_SPLIT, DIRECTIONS, DIRECTION_NAMES, TILE_TYPES
from utils import a_star

def generate_maze(grid_size=GRID_SIZE):
    """Generate a single maze with specified grid size."""
    maze = np.zeros((grid_size, grid_size), dtype=np.int32)
    start = (np.random.randint(0, grid_size), np.random.randint(0, grid_size))
    end = start
    while end == start:
        end = (np.random.randint(0, grid_size), np.random.randint(0, grid_size))
    maze[start] = TILE_TYPES['start']
    maze[end] = TILE_TYPES['end']
    walls_placed = 0
    max_walls = int(grid_size * grid_size * 0.3)  # ~30% walls
    while walls_placed < max_walls:
        x, y = np.random.randint(0, grid_size), np.random.randint(0, grid_size)
        if maze[x, y] == TILE_TYPES['open']:
            maze[x, y] = TILE_TYPES['wall']
            walls_placed += 1
    return maze, start, end

def get_labels(maze, start, path_length, grid_size=GRID_SIZE):
    """Compute labels for first step: 4 directions + noValidPath."""
    if path_length == "noValidPath":
        return [0, 0, 0, 0, 1]
    labels = [0] * 5
    end_pos = np.where(maze == TILE_TYPES['end'])
    if len(end_pos[0]) == 0 or len(end_pos[1]) == 0:
        raise ValueError("End tile not found in maze")
    end = (end_pos[0][0], end_pos[1][0])
    for i, (dx, dy) in enumerate(DIRECTIONS):
        nx, ny = start[0] + dx, start[1] + dy
        if not (0 <= nx < grid_size and 0 <= ny < grid_size) or maze[nx, ny] == 1:
            labels[i] = -1
        else:
            new_len = a_star(maze, (nx, ny), end)
            if new_len == "noValidPath":
                labels[i] = -1
            elif isinstance(path_length, int) and isinstance(new_len, int) and new_len == path_length - 1:
                labels[i] = 1
            else:
                labels[i] = 0.5
    labels = np.array(labels)
    labels = np.clip(labels, 0, 1)
    labels = labels / (labels.sum() + 1e-8) if labels.sum() > 0 else [0.25, 0.25, 0.25, 0.25, 0]
    return labels.tolist()

def generate_dataset(num_mazes, grid_size=GRID_SIZE):
    """Generate and save dataset of mazes."""
    os.makedirs("./mazes", exist_ok=True)
    train_data = []
    test_data = []
    for i in range(num_mazes):
        maze, start, end = generate_maze(grid_size)
        path_length = a_star(maze, start, end)
        labels = get_labels(maze, start, path_length, grid_size)
        start_x = np.zeros(grid_size)
        start_y = np.zeros(grid_size)
        start_x[start[0]] = 1
        start_y[start[1]] = 1
        data = {
            'maze': maze,
            'start_pos': start,
            'end_pos': end,
            'path_length': path_length,
            'labels': labels
        }
        if i < num_mazes * TRAIN_SPLIT:
            train_data.append(data)
        else:
            test_data.append(data)
    np.savez("./mazes/train.npz", data=train_data)
    np.savez("./mazes/test.npz", data=test_data)
    stats = {
        'total_mazes': num_mazes,
        'train_mazes': len(train_data),
        'test_mazes': len(test_data),
        'solvable': sum(1 for d in train_data + test_data if d['path_length'] != "noValidPath") / num_mazes
    }
    with open("./mazes/stats.json", 'w') as f:
        json.dump(stats, f, indent=2)

if __name__ == "__main__":
    generate_dataset(NUM_MAZES)