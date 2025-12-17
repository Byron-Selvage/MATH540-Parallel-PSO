# Code Directory

This directory contains the implementation of serial and parallel Particle Swarm Optimization for solving global optimization problems.

## Files

### Core Implementation Files

- **serial_pso.h** - Header file for the serial PSO algorithm.

- **serial_pso.c** - Implementation of the serial PSO algorithm.

- **parallel_pso.h** - Header file for the MPI-based parallel PSO implementation.

- **parallel_pso.c** - Implementation of the parallel PSO algorithm using MPI. 

### Utility Files

- **convenience.h** - Header file defining shared data structures and helper functions used by both serial and parallel implementations, including `Particle`, `OptimizationProblem`, and `PSOParams` structs.

- **convenience.c** - Implementation of utility functions.

### Visualization

- **scaling_visualization.py** - Python script that generates plots of strong and weak scaling performance data from the benchmark tests. 
