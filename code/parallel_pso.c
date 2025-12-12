/**
 * @file parallel_pso.c
 * @brief Implementation of asynchronous parallel Particle Swarm Optimization (PSO)
 * 
 * This file contains the implementation of an asynchronous parallel version of the 
 * Particle Swarm Optimization algorithm using MPI. The key difference from the serial
 * version is that processes do not wait for global synchronization between iterations,
 * allowing computation and communication to overlap for better performance.
 * 
 * @see https://www.geeksforgeeks.org/machine-learning/particle-swarm-optimization-pso-an-overview/
 */
#include "parallel_pso.h"
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>

/**
 * @brief Initialize local particles on this MPI process
 * @param particles Array of particles to initialize
 * @param num_particles Number of particles to initialize
 * @param problem Pointer to the optimization problem
 */
void initialize_local_particles(Particle* particles, int num_particles, OptimizationProblem* problem) {
    // TODO: Initialize each particle in the local array
    // Similar to initialize_particle in serial version, but for multiple particles
}

/**
 * @brief Update local particles using current global best (asynchronous)
 * @param particles Array of particles to update
 * @param num_particles Number of particles to update
 * @param global_best_position Pointer to the current global best position
 * @param problem Pointer to the optimization problem
 * @param params Pointer to the PSO parameters
 */
void update_local_particles(Particle* particles, int num_particles, float* global_best_position, OptimizationProblem* problem, PSOParams* params) {
    // TODO: Update each local particle
    // Should be able to call update_particle from serial_pso.h for each particle (I hope)
}

/**
 * @brief Find the best particle among local particles
 * @param particles Array of particles to search
 * @param num_particles Number of particles in the array
 * @param best_value Pointer to store the best value found
 * @param best_position Pointer to store the best position found
 * @param dim Dimension of the problem
 */
void find_local_best(Particle* particles, int num_particles, float* best_value, float* best_position, int dim) {
    // TODO: Search through local particles to find the best
    // Update best_value and best_position if a better solution is found

    // Maybe it would be better to have each process store its own best separately
    // From the known global best?
    // Then we would know when we we need to broadcast an update
    // TODO: THINK MORE 
}

/**
 * @brief Non-blocking send of local best to all other processes
 * @param best_position The best position to broadcast
 * @param best_value The best value to broadcast
 * @param dim Dimension of the problem
 * @param rank Current process rank
 * @param send_request Pointer to MPI request handle for async operation
 * @return 0 on success, non-zero on failure
 */
int async_broadcast_best(float* best_position, float best_value, int dim, int rank, MPI_Request* send_request) {
    // TODO: Use MPI to non-blockingly send the best solution
    // Pack best_position and best_value into a single buffer
    // Use send_request to track the async operation
    return 0;
}

/**
 * @brief Non-blocking check for incoming best solutions from other processes
 * @param global_best_position Current global best position (updated if better solution received)
 * @param global_best_value Current global best value (updated if better solution received)
 * @param dim Dimension of the problem
 * @param rank Current process rank
 * @param size Total number of processes
 * @return Number of updates received
 */
int async_receive_best(float* global_best_position, float* global_best_value, int dim, int rank, int size) {
    // TODO: Use MPI_Iprobe to check for incoming messages from other processes
    // If messages are available, use MPI_Recv to receive them
    // Update global_best_position and global_best_value if better solutions are received
    // Return the number of updates processed
    return 0;
}

/**
 * @brief Perform asynchronous parallel Particle Swarm Optimization using MPI
 * @param problem Pointer to the optimization problem
 * @param params Pointer to the PSO parameters
 * @param best_position Pointer to store the best position found
 * @param best_value Pointer to store the best value found
 * @return 0 on success, non-zero on failure
 * 
 * This function distributes particles across MPI processes and performs PSO optimization
 * without waiting for global synchronization between iterations.
 * 
 * @see https://www.geeksforgeeks.org/machine-learning/particle-swarm-optimization-pso-an-overview/
 */
int parallel_optimize(OptimizationProblem* problem, PSOParams* params, float* best_position, float* best_value) {
    // Get MPI information
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    // Validate input parameters
    if (!problem || !params || !best_position || !best_value) {
        return -1;
    }
    
    if (params->num_particles <= 0 || params->max_iters <= 0 || problem->dim <= 0) {
        return -1;
    }
    
    // Calculate particles per process
    int particles_per_process = params->num_particles / size;
    if (particles_per_process == 0) {
        if (rank == 0) {
            fprintf(stderr, "Error: Use more particles than processes\n");
        }
        return -1;
    }
    
    // TODO: Allocate memory for local particles
    // Particle* local_particles = ...
    
    // TODO: Initialize local particles
    // initialize_local_particles(...)
    
    // TODO: Initialize global best tracking variables
    // float global_best_value = FLT_MAX;
    // float* global_best_position = ...
    
    // TODO: Allocate buffers for asynchronous communication
    // MPI_Request send_request = MPI_REQUEST_NULL;
    
    // TODO: Main optimization loop
    for (int iter = 0; iter < params->max_iters; iter++) {
        // TODO: Update local particles
        
        // TODO: Find local best
        
        // TODO: If local best improved global best, async broadcast it
        
        // TODO: Check for incoming updates from other processes (non-blocking)
        
    }
    
    // TODO: Final synchronization to get true global best
    // MPI_Allreduce ?
    
    // TODO: Copy results to output parameters
    
    // TODO: Clean up allocated memory
    
    return 0;
}