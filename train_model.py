import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
import matplotlib.pyplot as plt
import os
from config import GRID_SIZE, NUM_EPOCHS, DIRECTIONS
from utils import a_star

def load_data(file_path, grid_size=GRID_SIZE):
    """Load NPZ dataset with binary labels for each direction."""
    data = np.load(file_path, allow_pickle=True)['data']
    X = []
    Y = []
    for item in data:
        maze = item['maze'].flatten()
        start_x = np.zeros(grid_size)
        start_y = np.zeros(grid_size)
        start_x[item['start_pos'][0]] = 1
        start_y[item['start_pos'][1]] = 1
        X.append(np.concatenate([maze, start_x, start_y]))
        labels = [0] * 4
        end = (np.where(item['maze'] == 3)[0][0], np.where(item['maze'] == 3)[1][0])
        path_length = item['path_length']
        if path_length != "noValidPath":
            for i, (dx, dy) in enumerate(DIRECTIONS):
                nx, ny = item['start_pos'][0] + dx, item['start_pos'][1] + dy
                if (0 <= nx < grid_size and 0 <= ny < grid_size and item['maze'][nx, ny] != 1):
                    new_len = a_star(item['maze'], (nx, ny), end)
                    if isinstance(new_len, int) and new_len == path_length - 1:
                        labels[i] = 1
        Y.append(labels + [1 if path_length == "noValidPath" else 0])
    return np.array(X), np.array(Y)

def multi_label_accuracy(y_true, y_pred, grid_size=GRID_SIZE):
    """Custom metric: Check if top predictions shorten path length."""
    tolerance = 1e-5
    max_prob = tf.reduce_max(y_pred, axis=-1, keepdims=True)
    top_preds = tf.cast(tf.abs(y_pred - max_prob) < tolerance, tf.int32)
    
    def check_shorten(maze, start, end, pred_idx):
        if pred_idx >= 4:
            return tf.cast(y_true[:, 4], tf.float32)
        dx, dy = DIRECTIONS[pred_idx]
        nx, ny = start[0] + dx, start[1] + dy
        if not (0 <= nx < grid_size and 0 <= ny < grid_size) or maze[nx, ny] == 1:
            return tf.zeros_like(y_true[:, 0], dtype=tf.float32)
        new_len = a_star(maze, (nx, ny), end)
        path_length = a_star(maze, start, end)
        return tf.cast(tf.logical_and(
            tf.not_equal(path_length, "noValidPath"),
            tf.equal(new_len, path_length - 1)
        ), tf.float32)
    
    match = tf.reduce_any(tf.equal(tf.argmax(y_true[:, :4], axis=-1), tf.argmax(top_preds[:, :4], axis=-1)), axis=-1)
    return tf.reduce_mean(tf.cast(match, tf.float32))

def build_model(grid_size=GRID_SIZE):
    """Build 3-hidden-layer neural network with 5 binary outputs."""
    model = Sequential([
        Input(shape=(grid_size * grid_size + 2 * grid_size,)),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(8, activation='relu'),
        Dense(5, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[multi_label_accuracy])
    return model

def plot_training_history(history):
    """Plot loss and accuracy curves."""
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['multi_label_accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_multi_label_accuracy'], label='Validation Accuracy')
    plt.title('Multi-Label Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig("./results/training_history.png", bbox_inches='tight')
    plt.close()

def train_model(num_epochs=NUM_EPOCHS, grid_size=GRID_SIZE):
    """Train and save the model."""
    os.makedirs("./results", exist_ok=True)
    X_train, Y_train = load_data("./mazes/train.npz", grid_size)
    X_test, Y_test = load_data("./mazes/test.npz", grid_size)
    model = build_model(grid_size)
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_test, Y_test),
        epochs=num_epochs,
        batch_size=32,
        verbose=1
    )
    model.save("./results/maze_model.keras")
    plot_training_history(history)
    test_loss, test_accuracy = model.evaluate(X_test, Y_test, verbose=0)
    print(f"Test Multi-Label Accuracy: {test_accuracy:.4f}")

if __name__ == "__main__":
    train_model()