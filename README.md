# Parallel Particle Swarm Optimization (PSO)

**Team Members:**   
Byron Selvage (Byron-Selvage)  
Ryan Nguyen (thebubble64-CFD)  

## Project Overview

This project implements a distributed memory parallel version of the Particle Swarm Optimization (PSO) algorithm using MPI. PSO is a metaheuristic optimization algorithm that finds the global minimum of objective functions by simulating the social behavior of bird flocking and fish schooling.

The project includes:
- **Serial implementation** - Single-process PSO for baseline comparison
- **Parallel implementation** - MPI-based distributed PSO with asynchronous communication
- **Test suite** - Unit and integration tests for correctness validation
- **Scalability analysis** - Strong and weak scaling studies to evaluate parallel performance

## Directory Structure

- **`code/`** - Core implementation files (serial and parallel PSO algorithms)
- **`tests/`** - Test suites for validating correctness of both implementations
- **`writeup/`** - Project writeup with results, scalability analysis, and figures

## Running

Run tests:
```bash
bash test.sh  # Run unit and integration tests
```

Run scaling tests:
```bash
sbatch strong_scaling.sh  
sbatch weak_scaling.sh   
```
