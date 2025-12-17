import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Set up paths
data_dir = 'proj2_Data'
files = {
    'particles_init_parallel': os.path.join(data_dir, 'writeup/particle_pos_data/particles_initial_all_ranks.csv'),
    'particles_final_parallel': os.path.join(data_dir, 'writeup/particle_pos_data/particles_final_all_ranks.csv'),
    'particles_init_serial': os.path.join(data_dir, 'writeup/particle_pos_data/particles_initial_serial.csv'),
    'particles_final_serial': os.path.join(data_dir, 'writeup/particle_pos_data/particles_final_serial.csv'),
}

# Load all data
data = {}
for name, filepath in files.items():
    df = pd.read_csv(filepath, header=None)
    df.columns = ['id', 'x', 'y']
    data[name] = df
    print(f"{name}: {len(df)} particles")

# Define Ackley function for contours
def ackley(x, y):
    return -20 * np.exp(-0.2 * np.sqrt(0.5 * (x**2 + y**2))) - np.exp(0.5 * (np.cos(2*np.pi*x) + np.cos(2*np.pi*y))) + np.e + 20

def get_process_assignments(n_particles=50):
    """
    Deterministic process assignment:
    Processes 0-1: 7 particles
    Processes 2-7: 6 particles
    """
    assignments = np.empty(n_particles, dtype=int)

    idx = 0
    for p in range(8):
        count = 7 if p < 2 else 6
        assignments[idx:idx + count] = p
        idx += count

    return assignments

process_colors = plt.cm.tab10(np.linspace(0, 1, 8))

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

dataset_names = [
    'particles_init_serial',
    'particles_final_serial',
    'particles_init_parallel',
    'particles_final_parallel'
]

plot_titles = [
    'Initial (Serial)',
    'Final (Serial)',
    'Initial (Parallel)',
    'Final (Parallel)'
]

for idx, (dataset_name, title) in enumerate(zip(dataset_names, plot_titles)):
    ax = axes[idx]
    particles = data[dataset_name].values
    x = particles[:, 1]
    y = particles[:, 2]
    
    if 'init' in dataset_name:
        x_min, x_max = -32.768, 32.768
        y_min, y_max = -32.768, 32.768
    else:
        x_min, x_max = x.min() - 1, x.max() + 1
        y_min, y_max = y.min() - 1, y.max() + 1
    
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 100),
        np.linspace(y_min, y_max, 100)
    )
    zz = ackley(xx, yy)
    
    # Plot contours
    contours = ax.contour(xx, yy, zz, levels=15, colors='gray', alpha=0.4, linewidths=0.8)
    ax.clabel(contours, inline=True, fontsize=8)
    
    # Plot particles
    if 'parallel' in dataset_name:
        # Color by process
        process_assignments = get_process_assignments(len(x))
        for process_id in range(8):
            mask = process_assignments == process_id
            ax.scatter(
                x[mask], y[mask],
                color=process_colors[process_id],
                s=100, alpha=0.7, edgecolors='black', linewidth=1,
                label=f'Process {process_id}'
            )
        ax.legend(fontsize=8, loc='upper right', ncol=2)
    else:
        ax.scatter(x, y, c='red', s=100, alpha=0.7, edgecolors='black', linewidth=1)
    
    ax.set_xlabel('X', fontsize=10)
    ax.set_ylabel('Y', fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')

plt.tight_layout()
plt.savefig('particles_visualization.png', dpi=150, bbox_inches='tight')
