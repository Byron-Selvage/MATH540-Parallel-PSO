# This script is to visualize particle positions from a CSV file.

import matplotlib.pyplot as plt
import pandas as pd
import os

def plot_particles(csv_file, title):
    df = pd.read_csv(csv_file, header=None)
    # Assume columns: index, x1, x2, x3, x4, ...
    plt.scatter(df[1], df[2], alpha=0.7)
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title(title)
    plt.grid(True)

def visualize_particles():
    base_dir = "writeup/particle_pos_data"
    files_titles = [
        ("particles_initial_serial.csv", "Serial Initial"),
        ("particles_final_serial.csv", "Serial Final"),
        ("particles_initial_all_ranks.csv", "Parallel Initial"),
        ("particles_final_all_ranks.csv", "Parallel Final"),
    ]
    plt.figure(figsize=(12, 10))
    for i, (fname, title) in enumerate(files_titles, 1):
        plt.subplot(2, 2, i)
        plot_particles(os.path.join(base_dir, fname), title)
    plt.tight_layout()
    plt.savefig("writeup/figures/particle_positions.png")
    plt.show()

# Run the visualization
visualize_particles()