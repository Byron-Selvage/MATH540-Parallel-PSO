# This is a script to visualize the strong and weak scaling results 

import matplotlib.pyplot as plt
import numpy as np

# Strong Scaling Visualization

strong_scaling_times = [0.229296, 
                        0.112845,
                        0.057452,
                        0.030230,
                        0.015642,
                        0.007969]

strong_scaling_procs = [1, 2, 4, 8, 16, 32]

# Plots
plt.figure(figsize=(10, 5))
plt.plot(strong_scaling_procs, strong_scaling_times, marker='o', color = 'r')
plt.title('Strong Scaling of Parallel PSO')
plt.xlabel('Number of Processes')
plt.ylabel('Execution Time (seconds)')
plt.xticks(strong_scaling_procs, strong_scaling_procs)

# Save the plot in writeup/figures
plt.savefig('writeup/figures/strong_scaling.png')


# Weak Scaling Visualization
# for 8 cores

weak_scaling_times = [
    0.229499,
    0.233408,
    0.227985,
    0.229628,
    0.254910,
    0.231243
]

weak_scaling_procs = [1, 2, 4, 8, 16, 32]
weak_scaling_particles = [1000, 2000, 4000, 8000, 16000, 32000]

# Plots
plt.figure(figsize=(10, 5))
plt.plot(weak_scaling_particles, weak_scaling_times, marker='o', color = 'b')
plt.title('Weak Scaling of Parallel PSO')
plt.xlabel('Number of Particles')
plt.ylabel('Execution Time (seconds)')
plt.xticks(weak_scaling_particles, weak_scaling_particles, rotation=315)

# Save the plot in writeup/figures  
plt.savefig('writeup/figures/weak_scaling.png')