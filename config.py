# config.py
GRID_SIZE = 12
NUM_MAZES = 500
NUM_EPOCHS = 10
TRAIN_SPLIT = 0.8
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, down, left, right
DIRECTION_NAMES = ['up', 'down', 'left', 'right']
TILE_TYPES = {'open': 0, 'wall': 1, 'start': 2, 'end': 3}