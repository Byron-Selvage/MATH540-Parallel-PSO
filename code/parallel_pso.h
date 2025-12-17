/**
 * @file parallel_pso.h
 * @brief Header file for asynchronous parallel Particle Swarm Optimization implementation
 * 
 * This implementation uses MPI for parallel computation with asynchronous communication.
 * Unlike the serial version, processes do not wait for global synchronization between
 * iterations, allowing for better performance through overlapped computation and communication.
 * 
 * @see https://www.geeksforgeeks.org/machine-learning/particle-swarm-optimization-pso-an-overview/
 */
#ifndef PARALLEL_PSO_H
#define PARALLEL_PSO_H

#include "convenience.h"
#include <mpi.h>

/**
 * @brief Initialize local particles on this MPI process
 * @param particles Array of particles to initialize
 * @param num_particles Number of particles to initialize
 * @param problem Pointer to the optimization problem
 */
void initialize_local_particles(Particle* particles, int num_particles, OptimizationProblem* problem);

/**
 * @brief Update local particles using current global best known to this process
 * @param particles Array of particles to update
 * @param num_particles Number of particles to update
 * @param global_best_position Pointer to the current global best position
 * @param problem Pointer to the optimization problem
 * @param params Pointer to the PSO parameters
 */
void update_local_particles(Particle* particles, int num_particles, float* global_best_position, OptimizationProblem* problem, PSOParams* params);

/**
 * @brief Find the best particle among local particles
 * @param particles Array of particles to search
 * @param num_particles Number of particles in the array
 * @param best_value Pointer to store the best value found
 * @param best_position Pointer to store the best position found
 * @param dim Dimension of the problem
 */
void find_local_best(Particle* particles, int num_particles, float* best_value, float* best_position, int dim);

/**
 * @brief Non-blocking send of local best to all other processes
 * @param best_position The best position to broadcast
 * @param best_value The best value to broadcast
 * @param dim Dimension of the problem
 * @param rank Current process rank
 * @param send_buffer Pre-allocated buffer from pool (size >= dim + 1)
 * @return 0 on success, non-zero on failure
 */
int broadcast_best(float* best_position, float best_value, int dim, int rank, float* send_buffer);

/**
 * @brief Non-blocking check for incoming best solutions from other processes
 * @param global_best_position Current global best position (updated if better solution received)
 * @param global_best_value Current global best value (updated if better solution received)
 * @param dim Dimension of the problem
 * @param rank Current process rank
 * @param size Total number of processes
 * @return Number of updates received
 */
int receive_best(float* global_best_position, float* global_best_value, int dim, int rank, int size);

/**
 * @brief Perform asynchronous parallel Particle Swarm Optimization using MPI
 * @param problem Pointer to the optimization problem
 * @param params Pointer to the PSO parameters
 * @param best_position Pointer to store the best position found
 * @param best_value Pointer to store the best value found
 * @param save_particles Flag to enable/disable saving particle positions to CSV
 * @return 0 on success, non-zero on failure
 * 
 * This function distributes particles across MPI processes and performs PSO optimization
 * without waiting for global synchronization between iterations. Every iteration each process:
 * 1. Updates its local particles
 * 2. Non-blockingly broadcasts improvements
 * 3. Non-blockingly checks for updates from other processes
 * 4. Immediately proceeds to next iteration
 * 
 * @see https://www.geeksforgeeks.org/machine-learning/particle-swarm-optimization-pso-an-overview/
 */
int parallel_optimize(OptimizationProblem* problem, PSOParams* params, float* best_position, float* best_value, int save_particles);

#endif