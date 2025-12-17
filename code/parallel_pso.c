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
#include "serial_pso.h"
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>
#include <stdio.h>

/**
 * @brief Initialize local particles on this MPI process
 * @param particles Array of particles to initialize
 * @param num_particles Number of particles to initialize
 * @param problem Pointer to the optimization problem
 */
void initialize_local_particles(Particle* particles, int num_particles, OptimizationProblem* problem) {
    for (int i = 0; i < num_particles; i++) {
        initialize_particle(&particles[i], problem);
    }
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
    for (int i = 0; i < num_particles; i++) {
        update_particle(&particles[i], global_best_position, problem, params);
    }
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
    *best_value = FLT_MAX;
    
    for (int i = 0; i < num_particles; i++) {
        if (particles[i].best_value < *best_value) {
            *best_value = particles[i].best_value;
            memcpy(best_position, particles[i].best_position, dim * sizeof(float));
        }
    }
}

/**
 * @brief Non-blocking send of local best to all other processes
 * @param best_position The best position to broadcast
 * @param best_value The best value to broadcast
 * @param dim Dimension of the problem
 * @param rank Current process rank
 * @param send_buffer Pre-allocated buffer from pool (size >= dim + 1)
 * @return 0 on success, non-zero on failure
 */
int broadcast_best(float* best_position, float best_value, int dim, int rank, float* send_buffer) {
    // Pack position and value into buffer
    // Buffer format: [best_value, position[0], position[1], ..., position[dim-1]]
    send_buffer[0] = best_value;
    memcpy(&send_buffer[1], best_position, dim * sizeof(float));
    
    // Get MPI size to determine number of processes
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    // Send to all other processes using non-blocking send
    // Use tag = rank to identify the sender
    for (int dest = 0; dest < size; dest++) {
        if (dest != rank) {
            MPI_Request req;
            MPI_Isend(send_buffer, dim + 1, MPI_FLOAT, dest, rank, MPI_COMM_WORLD, &req);
        }
    }
    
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
int receive_best(float* global_best_position, float* global_best_value, int dim, int rank, int size) {
    int updates_received = 0;
    int flag;
    MPI_Status status;
    
    // Allocate buffer to receive data
    float* recv_buffer = (float*)malloc((dim + 1) * sizeof(float));
    if (!recv_buffer) {
        return 0;
    }
    
    // Check for messages from all other processes
    for (int source = 0; source < size; source++) {
        if (source == rank) {
            continue;
        }
        
        // Probe to check if message is available from this source
        MPI_Iprobe(source, source, MPI_COMM_WORLD, &flag, &status);
        
        while (flag) {
            // Message is available, receive it
            MPI_Recv(recv_buffer, dim + 1, MPI_FLOAT, source, source, MPI_COMM_WORLD, &status);
            
            float received_value = recv_buffer[0];
            
            // Update global best if received value is better
            if (received_value < *global_best_value) {
                *global_best_value = received_value;
                memcpy(global_best_position, &recv_buffer[1], dim * sizeof(float));
                updates_received++;
            }
            
            // Check if there are more messages from this source
            // This could happen if one process is running significantly faster than others
            // But I doubt it will happen in practice
            MPI_Iprobe(source, source, MPI_COMM_WORLD, &flag, &status);
        }
    }
    
    free(recv_buffer);
    return updates_received;
}

/**
 * @brief Perform asynchronous parallel Particle Swarm Optimization using MPI
 * @param problem Pointer to the optimization problem
 * @param params Pointer to the PSO parameters
 * @param best_position Pointer to store the best position found
 * @param best_value Pointer to store the best value found
 * @param save_particles Flag to enable/disable saving particle positions to CSV
 * @return 0 on success, non-zero on failure
 * 
 * This function distributes particles across MPI processes.
 * Each process runs iterations of the PSO algorithm on its own subset of particles,
 * after each iteration, the process sends its best solution if it improved the global best
 * and checks for incoming best solutions from other processes.
 * 
 * This is implemented in a non-blocking manner, allowing each process to
 * continue running iterations without waiting for other processes to complete their iterations.
 * 
 * To communicate improved solutions, we cycle through a pool of send buffers to
 * allow multiple sends to be in-flight at once, thus avoiding blocking waits.
 * 
 * Technically, there could be a memory leak here if one process manages to improve
 * the global best more than the size of the buffer pool times in a row before other processes
 * have a chance to receive and process them. However, if processes are running
 * at this significant of a difference in speed, we've already got bigger problems.
 * 
 * @see https://www.geeksforgeeks.org/machine-learning/particle-swarm-optimization-pso-an-overview/
 */
int parallel_optimize(OptimizationProblem* problem, PSOParams* params, float* best_position, float* best_value, int save_particles) {
    // Get MPI information
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Set unique seed per process
    set_random_seed(42 + rank);
    
    // Validate input parameters
    if (!problem || !params || !best_position || !best_value) {
        return -1;
    }
    
    if (params->num_particles <= 0 || params->max_iters <= 0 || problem->dim <= 0) {
        return -1;
    }
    
    // Calculate particles per process
    int particles_per_process = params->num_particles / size;
    int remainder = params->num_particles % size;
    
    // Distribute remainder particles to first 'remainder' processes
    if (rank < remainder) {
        particles_per_process++;
    }
    
    // Allocate memory for local particles
    Particle* local_particles = (Particle*)malloc(particles_per_process * sizeof(Particle));
    if (!local_particles) {
        return -1;
    }
    
    // Allocate memory for each particle's arrays
    for (int i = 0; i < particles_per_process; i++) {
        local_particles[i].position = (float*)malloc(problem->dim * sizeof(float));
        local_particles[i].velocity = (float*)malloc(problem->dim * sizeof(float));
        local_particles[i].best_position = (float*)malloc(problem->dim * sizeof(float));
        
        if (!local_particles[i].position || !local_particles[i].velocity || !local_particles[i].best_position) {
            for (int j = 0; j <= i; j++) {
                free(local_particles[j].position);
                free(local_particles[j].velocity);
                free(local_particles[j].best_position);
            }
            free(local_particles);
            return -1;
        }
    }
    
    // Initialize local particles
    initialize_local_particles(local_particles, particles_per_process, problem);

    // Save initial particle positions for this rank
    if (save_particles) {
        int save_particles_flag = 1;
        save_all_particles_csv("particles_initial_all_ranks.csv", local_particles, particles_per_process, problem->dim, save_particles_flag, MPI_COMM_WORLD);
    } 
    
    // Initialize global best tracking variables
    float local_best_value;
    float global_best_value = FLT_MAX;
    float* local_best_position = (float*)malloc(problem->dim * sizeof(float));
    float* global_best_position = (float*)malloc(problem->dim * sizeof(float));
    
    if (!local_best_position || !global_best_position) {
        for (int i = 0; i < particles_per_process; i++) {
            free(local_particles[i].position);
            free(local_particles[i].velocity);
            free(local_particles[i].best_position);
        }
        free(local_particles);
        free(local_best_position);
        free(global_best_position);
        return -1;
    }
    
    // Allocate a pool of 10 send buffers
    float* send_buffer_pool[10];
    int current_buffer_idx = 0;
    
    for (int i = 0; i < 10; i++) {
        send_buffer_pool[i] = (float*)malloc((problem->dim + 1) * sizeof(float));
        if (!send_buffer_pool[i]) {
            for (int j = 0; j < i; j++) {
                free(send_buffer_pool[j]);
            }
            for (int j = 0; j < particles_per_process; j++) {
                free(local_particles[j].position);
                free(local_particles[j].velocity);
                free(local_particles[j].best_position);
            }
            free(local_particles);
            free(local_best_position);
            free(global_best_position);
            return -1;
        }
    }
    
    // Find initial local best
    find_local_best(local_particles, particles_per_process, &local_best_value, local_best_position, problem->dim);
    
    // Initialize global best with local best
    global_best_value = local_best_value;
    memcpy(global_best_position, local_best_position, problem->dim * sizeof(float));
    
    // Main pso loop
    for (int iter = 0; iter < params->max_iters; iter++) {
        // Update local particles with current global best
        update_local_particles(local_particles, particles_per_process, global_best_position, problem, params);
        
        // Find local best after update
        find_local_best(local_particles, particles_per_process, &local_best_value, local_best_position, problem->dim);
        
        // If local best improved global best, broadcast it
        if (local_best_value < global_best_value) {
            global_best_value = local_best_value;
            memcpy(global_best_position, local_best_position, problem->dim * sizeof(float));
            
            // Use buffer from pool and rotate
            float* send_buffer = send_buffer_pool[current_buffer_idx];
            current_buffer_idx = (current_buffer_idx + 1) % 10;
            
            broadcast_best(global_best_position, global_best_value, problem->dim, rank, send_buffer);
        }
        
        // Check for incoming updates from other processes
        receive_best(global_best_position, &global_best_value, problem->dim, rank, size);
    }
    
    // Final synchronization to get true global best across all processes
    // First, collect all best values
    float all_best_values[size];
    MPI_Allgather(&global_best_value, 1, MPI_FLOAT, all_best_values, 1, MPI_FLOAT, MPI_COMM_WORLD);
    
    // Find rank with the best value
    int best_rank = 0;
    float final_best_value = all_best_values[0];
    for (int i = 1; i < size; i++) {
        if (all_best_values[i] < final_best_value) {
            final_best_value = all_best_values[i];
            best_rank = i;
        }
    }
    
    // Broadcast the best position from the rank with best value
    if (rank == best_rank) {
        memcpy(best_position, global_best_position, problem->dim * sizeof(float));
    }
    MPI_Bcast(best_position, problem->dim, MPI_FLOAT, best_rank, MPI_COMM_WORLD);
    
    // Copy result to output
    *best_value = final_best_value;

    // Save final particle positions 
    if (save_particles) {
        int save_particles_flag = 1;
        save_all_particles_csv("particles_final_all_ranks.csv", local_particles, particles_per_process, problem->dim, save_particles_flag, MPI_COMM_WORLD);
    }

    // Clean up
    for (int i = 0; i < 10; i++) {
        free(send_buffer_pool[i]);
    }
    for (int i = 0; i < particles_per_process; i++) {
        free(local_particles[i].position);
        free(local_particles[i].velocity);
        free(local_particles[i].best_position);
    }
    free(local_particles);
    free(local_best_position);
    free(global_best_position);
    
    return 0;
}
