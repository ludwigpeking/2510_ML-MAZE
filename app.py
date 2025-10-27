import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from config import GRID_SIZE, DIRECTIONS, DIRECTION_NAMES, TILE_TYPES, NUM_EPOCHS, NUM_MAZES
from maze_generator import generate_maze, get_labels, generate_dataset
from train_model import train_model, multi_label_accuracy
from utils import a_star

def plot_maze(maze, path_length, grid_size):
    """Plot maze with path length displayed."""
    plt.figure(figsize=(5, 5))
    img = np.zeros((grid_size, grid_size, 3))
    for i in range(grid_size):
        for j in range(grid_size):
            val = maze[i, j]
            if val == TILE_TYPES['open']:
                img[i, j] = plt.cm.colors.to_rgba('white')[:3]
            elif val == TILE_TYPES['wall']:
                img[i, j] = plt.cm.colors.to_rgba('black')[:3]
            elif val == TILE_TYPES['start']:
                img[i, j] = plt.cm.colors.to_rgba('green')[:3]
            elif val == TILE_TYPES['end']:
                img[i, j] = plt.cm.colors.to_rgba('red')[:3]
    plt.imshow(img)
    plt.title(f"Path Length: {path_length}")
    plt.grid(True, color='gray', linestyle='--')
    plt.xticks(np.arange(0, grid_size, 1))
    plt.yticks(np.arange(0, grid_size, 1))
    return plt.gcf()

def plot_maze_with_prediction(maze, start, predicted_dir, path_length, grid_size):
    """Plot maze with predicted first step and path length."""
    plt.figure(figsize=(5, 5))
    img = np.zeros((grid_size, grid_size, 3))
    for i in range(grid_size):
        for j in range(grid_size):
            val = maze[i, j]
            if val == TILE_TYPES['open']:
                img[i, j] = plt.cm.colors.to_rgba('white')[:3]
            elif val == TILE_TYPES['wall']:
                img[i, j] = plt.cm.colors.to_rgba('black')[:3]
            elif val == TILE_TYPES['start']:
                img[i, j] = plt.cm.colors.to_rgba('green')[:3]
            elif val == TILE_TYPES['end']:
                img[i, j] = plt.cm.colors.to_rgba('red')[:3]
    plt.imshow(img)
    plt.title(f"Path Length: {path_length}")
    if predicted_dir is not None and predicted_dir < 4:
        dx, dy = DIRECTIONS[predicted_dir]
        plt.arrow(start[1], start[0], dy * 0.4, dx * 0.4, color='yellow', head_width=0.3)
    plt.grid(True, color='gray', linestyle='--')
    plt.xticks(np.arange(0, grid_size, 1))
    plt.yticks(np.arange(0, grid_size, 1))
    return plt.gcf()

def load_model(grid_size):
    """Load trained model with error handling and input shape validation."""
    model_path = "./results/maze_model.keras"
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path, custom_objects={'multi_label_accuracy': multi_label_accuracy})
        expected_input_shape = grid_size * grid_size + 2 * grid_size
        if model.input_shape[1] != expected_input_shape:
            st.warning(f"Loaded model expects grid size with input shape {model.input_shape[1]} (grid size ~{int((model.input_shape[1] - 2 * (model.input_shape[1] ** 0.5)) ** 0.5)}), but selected grid size is {grid_size}. Please retrain the model.")
            return None
        return model
    else:
        st.warning("Model file not found at ./results/maze_model.keras. Please train the model first.")
        return None

def predict_first_step(model, maze, start, grid_size):
    """Predict first step for a maze."""
    if model is None:
        return None, None
    maze_flat = maze.flatten()
    start_x = np.zeros(grid_size)
    start_y = np.zeros(grid_size)
    start_x[start[0]] = 1
    start_y[start[1]] = 1
    input_data = np.concatenate([maze_flat, start_x, start_y])[np.newaxis, :]
    pred = model.predict(input_data, verbose=0)
    return np.argmax(pred, axis=1)[0] if pred is not None else None, pred[0] if pred is not None else None

def load_dataset(file_path):
    """Load NPZ dataset."""
    return np.load(file_path, allow_pickle=True)['data']

def main():
    st.title("Maze AI Navigator")
    
    # Configuration sliders
    st.sidebar.header("Configuration")
    grid_size = st.sidebar.slider("Grid Size", 5, 20, GRID_SIZE)
    num_mazes = st.sidebar.slider("Number of Mazes", 100, 100000, NUM_MAZES, step=100)
    num_epochs = st.sidebar.slider("Training Epochs", 1, 50, NUM_EPOCHS)
    
    tab1, tab2, tab3, tab4 = st.tabs(["Generate Mazes", "Train Model", "Test Maze", "View Dataset"])
    
    with tab1:
        st.header("Generate Mazes")
        if st.button("Generate Dataset"):
            generate_dataset(num_mazes, grid_size)
            st.success(f"Generated {num_mazes} mazes in ./mazes/train.npz and ./mazes/test.npz")
            st.write("Check ./mazes/stats.json for dataset statistics.")
    
    with tab2:
        st.header("Train Model")
        if st.button("Train"):
            train_model(num_epochs, grid_size)
            st.success("Model trained and saved in ./results/")
            st.image("./results/training_history.png", caption="Training History")
    
    with tab3:
        st.header("Test Maze")
        model = load_model(grid_size)
        if model is None:
            st.warning("Please train a model with the selected grid size.")
        else:
            maze, start, end = generate_maze(grid_size)
            path_length = a_star(maze, start, end)
            predicted_dir, pred_probs = predict_first_step(model, maze, start, grid_size)
            fig = plot_maze_with_prediction(maze, start, predicted_dir, path_length, grid_size)
            st.pyplot(fig)
            if predicted_dir is not None:
                pred_label = DIRECTION_NAMES[predicted_dir] if predicted_dir < 4 else "noValidPath"
                st.write(f"Predicted First Step: {pred_label}")
                st.write(f"Prediction Probabilities: {dict(zip(DIRECTION_NAMES + ['noValidPath'], pred_probs.round(3)))}")
            st.write(f"Path Length: {path_length}")
            os.makedirs("./results", exist_ok=True)
            plt.savefig("./results/test_maze.png", bbox_inches='tight')
            plt.close()
    
    with tab4:
        st.header("View Dataset")
        dataset_type = st.selectbox("Select Dataset", ["Train", "Test"])
        file_path = f"./mazes/{dataset_type.lower()}.npz"
        if os.path.exists(file_path):
            dataset = load_dataset(file_path)
            max_index = len(dataset) - 1
            maze_index = st.slider("Maze Index", 0, max_index, 0)
            maze_data = dataset[maze_index]
            maze = maze_data['maze']
            start = maze_data['start_pos']
            path_length = maze_data['path_length']
            # Use maze's actual dimensions
            maze_grid_size = maze.shape[0]
            if maze_grid_size != grid_size:
                st.warning(f"Dataset maze has grid size {maze_grid_size}, but selected grid size is {grid_size}. Regenerate dataset to match?")
                if st.button("Regenerate Dataset"):
                    generate_dataset(num_mazes, grid_size)
                    st.success(f"Generated {num_mazes} mazes with grid size {grid_size}.")
                    dataset = load_dataset(file_path)
                    max_index = len(dataset) - 1
                    maze_index = min(maze_index, max_index)
                    maze_data = dataset[maze_index]
                    maze = maze_data['maze']
                    start = maze_data['start_pos']
                    path_length = maze_data['path_length']
                    maze_grid_size = maze.shape[0]
            fig = plot_maze(maze, path_length, maze_grid_size)
            st.pyplot(fig)
            st.write(f"Maze Index: {maze_index}")
            st.write(f"Path Length: {path_length}")
            st.write(f"Start Position: {start}")
            st.write(f"End Position: {maze_data['end_pos']}")
            st.write(f"Labels: {dict(zip(DIRECTION_NAMES + ['noValidPath'], maze_data['labels']))}")
            os.makedirs("./results", exist_ok=True)
            plt.savefig(f"./results/viewed_maze_{maze_index}.png", bbox_inches='tight')
            plt.close()
        else:
            st.warning(f"{dataset_type} dataset not found. Please generate mazes first.")

if __name__ == "__main__":
    main()