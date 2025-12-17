/**
 * @file serial_pso.h
 * @brief Header file for serial Particle Swarm Optimization implementation
 * 
 * @see https://www.geeksforgeeks.org/machine-learning/particle-swarm-optimization-pso-an-overview/
 */
#ifndef SERIAL_PSO_H
#define SERIAL_PSO_H

#include "convenience.h"

/**
 * @brief Initialize a particle with random position and velocity
 * @param particle Pointer to the particle to initialize
 * @param problem Pointer to the optimization problem
 */
void initialize_particle(Particle* particle, OptimizationProblem* problem);

/**
 * @brief Update particle velocity and position
 * @param particle Pointer to the particle to update
 * @param global_best_position Pointer to the global best position
 * @param problem Pointer to the optimization problem
 * @param params Pointer to the PSO parameters
 */
void update_particle(Particle* particle, float* global_best_position, OptimizationProblem* problem, PSOParams* params);

/**
 * @brief Perform serial Particle Swarm Optimization
 * @param problem Pointer to the optimization problem
 * @param params Pointer to the PSO parameters
 * @param best_position Pointer to store the best position found
 * @param best_value Pointer to store the best value found
 * @param save_particles Flag to enable saving particle positions to CSV
 * @return 0 on success, non-zero on failure
 * 
 * @see https://www.geeksforgeeks.org/machine-learning/particle-swarm-optimization-pso-an-overview/
 */
int serial_optimize(OptimizationProblem* problem, PSOParams* params, float* best_position, float* best_value, int save_particles);

#endif
