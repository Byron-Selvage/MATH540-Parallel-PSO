/**
 * @file serial_pso.c
 * @brief Implementation of serial Particle Swarm Optimization (PSO)
 * 
 * This file contains the implementation of a serial version of the Particle Swarm Optimization algorithm.
 * It includes functions to initialize particles, update their positions and velocities, and perform the optimization process.
 * 
 * @see https://www.geeksforgeeks.org/machine-learning/particle-swarm-optimization-pso-an-overview/
 */
#include "serial_pso.h"
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <math.h>

/**
 * @brief Initialize a particle with random position and velocity
 * @param particle Pointer to the particle to initialize
 * @param problem Pointer to the optimization problem
 */
void initialize_particle(Particle* particle, OptimizationProblem* problem) {
    for (int i = 0; i < problem->dim; i++) {
        // Random position within bounds
        particle->position[i] = problem->lower_bound + rand_float() * (problem->upper_bound - problem->lower_bound);
        
        // Random velocity in range [- (xMax - xMin), (xMax - xMin)]
        float range = problem->upper_bound - problem->lower_bound;
        particle->velocity[i] = -range + rand_float() * 2.0f * range;
        
        // Initialize personal best
        particle->best_position[i] = particle->position[i];
    }
    
    // Evaluate initial position and set as best value
    particle->best_value = problem->func(particle->position, problem->dim);
}

/**
 * @brief Update particle velocity and position
 * @param particle Pointer to the particle to update
 * @param global_best_position Pointer to the global best position
 * @param problem Pointer to the optimization problem
 * @param params Pointer to the PSO parameters
 */
void update_particle(Particle* particle, float* global_best_position,  OptimizationProblem* problem, PSOParams* params) {
    for (int i = 0; i < problem->dim; i++) {
        float r1 = rand_float();
        float r2 = rand_float();
        
        // Update velocity
        particle->velocity[i] = params->w * particle->velocity[i] +
                                params->c1 * r1 * (particle->best_position[i] - particle->position[i]) +
                                params->c2 * r2 * (global_best_position[i] - particle->position[i]);
        
        // Update position
        particle->position[i] += particle->velocity[i];
        
        // Clamp position to bounds
        if (particle->position[i] < problem->lower_bound) {
            particle->position[i] = problem->lower_bound;
            particle->velocity[i] *= -0.25f;
        } else if (particle->position[i] > problem->upper_bound) {
            particle->position[i] = problem->upper_bound;
            particle->velocity[i] *= -0.25f;
        }
    }
    
    // Evaluate new position
    float value = problem->func(particle->position, problem->dim);
    
    // Update personal best if improved
    if (value < particle->best_value) {
        particle->best_value = value;
        memcpy(particle->best_position, particle->position, problem->dim * sizeof(float));
    }
}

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
int serial_optimize(OptimizationProblem* problem, PSOParams* params, float* best_position, float* best_value, int save_particles) {
    // Validate input parameters
    if (!problem || !params || !best_position || !best_value) {
        return -1;
    }
    
    if (params->num_particles <= 0 || params->max_iters <= 0 || problem->dim <= 0) {
        return -1;
    }
    
    // Allocate memory for particles
    Particle* particles = (Particle*)malloc(params->num_particles * sizeof(Particle));
    if (!particles) {
        return -1;
    }
    
    // Allocate memory for each particle's arrays
    for (int i = 0; i < params->num_particles; i++) {
        particles[i].position = (float*)malloc(problem->dim * sizeof(float));
        particles[i].velocity = (float*)malloc(problem->dim * sizeof(float));
        particles[i].best_position = (float*)malloc(problem->dim * sizeof(float));
        
        if (!particles[i].position || !particles[i].velocity || !particles[i].best_position) {
            // Clean up on allocation failure
            for (int j = 0; j <= i; j++) {
                free(particles[j].position);
                free(particles[j].velocity);
                free(particles[j].best_position);
            }
            free(particles);
            return -1;
        }
    }
    
    // Allocate memory for global best position
    float* global_best_position = (float*)malloc(problem->dim * sizeof(float));
    if (!global_best_position) {
        for (int i = 0; i < params->num_particles; i++) {
            free(particles[i].position);
            free(particles[i].velocity);
            free(particles[i].best_position);
        }
        free(particles);
        return -1;
    }
    
    // Initialize particles
    float global_best_value = FLT_MAX;
    for (int i = 0; i < params->num_particles; i++) {
        initialize_particle(&particles[i], problem);
        
        // Update global best if this particle is better
        if (particles[i].best_value < global_best_value) {
            global_best_value = particles[i].best_value;
            memcpy(global_best_position, particles[i].best_position,  problem->dim * sizeof(float));
        }
    }

    // Save particle positions before optimization
    if (save_particles){
        int save_particles_flag = 1;
        save_particles_csv("particles_initial_serial.csv", particles, params->num_particles, problem->dim, save_particles_flag);
    }
    
    // Main PSO loop
    for (int iter = 0; iter < params->max_iters; iter++) {
        // Update all particles
        for (int i = 0; i < params->num_particles; i++) {
            update_particle(&particles[i], global_best_position, problem, params);
        }
        
        // After all particles are updated, find new global best
        for (int i = 0; i < params->num_particles; i++) {
            if (particles[i].best_value < global_best_value) {
                global_best_value = particles[i].best_value;
                memcpy(global_best_position, particles[i].best_position, problem->dim * sizeof(float));
            }
        }
    }
    
    // Copy results to output
    *best_value = global_best_value;
    memcpy(best_position, global_best_position, problem->dim * sizeof(float));

    // Save particle positions after optimization
    if (save_particles){
        int save_particles_flag = 1;
        save_particles_csv("particles_final_serial.csv", particles, params->num_particles, problem->dim, save_particles_flag);
    }
    
    // Clean up
    for (int i = 0; i < params->num_particles; i++) {
        free(particles[i].position);
        free(particles[i].velocity);
        free(particles[i].best_position);
    }
    free(particles);
    free(global_best_position);
    
    return 0;
}
