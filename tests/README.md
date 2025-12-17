# Tests Directory

This directory contains unit and integration tests for validating both serial and parallel Particle Swarm Optimization implementations.

## Files

- **test_serial.c** - Test suite for the serial PSO implementation. 

- **test_parallel.c** - Test suite for the MPI-based parallel PSO implementation. Contains 8 unit tests and 4 integration tests.

- **benchmark_functions.h** - Header file declaring standard benchmark optimization functions (Sphere, Rastrigin, Rosenbrock, Ackley, Styblinski-Tang). used for testing PSO convergence. Each function has a known global optimum that PSO should find.

- **benchmark_functions.c** - Implementation of benchmark test functions with their known global minima and bounds.
