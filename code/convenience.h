/**
 * @file convenience.h
 * @brief Convenience functions and data structures for PSO implementations and tests
 */
#ifndef CONVENIENCE_H
#define CONVENIENCE_H
#include <mpi.h>

typedef float (*ObjectiveFunction)(float* position, int dim);

typedef struct {
    ObjectiveFunction func;  // Pointer to the objective function
    int dim;                 // Dimension of the problem
    float lower_bound;       // Lower bound
    float upper_bound;       // Upper bound
} OptimizationProblem;

typedef struct {
    int num_particles;      // Number of particles in the swarm
    int max_iters;          // Maximum number of iterations
    float w;                // Inertia weight
    float c1;               // Cognitive coefficient
    float c2;               // Social coefficient
} PSOParams;

typedef struct {
    float* position;        // Current position of the particle
    float* velocity;        // Current velocity of the particle
    float* best_position;   // Best position found by the particle
    float best_value;       // Best value found by the particle
} Particle;

/**
 * @brief Set the random seed for reproducible results
 * @param seed The seed value for the random number generator
 */
void set_random_seed(unsigned int seed);

/**
 * @brief Generate a random float between 0 and 1
 * @return Random float in [0, 1]
 */
float rand_float();

/**
 * @brief Check if two floats are equal within a given epsilon
 * @param a First float
 * @param b Second float
 * @param epsilon Tolerance for equality
 * @return 1 if |a - b| < epsilon, 0 otherwise
 */
int equals(float a, float b, float epsilon);

/**
 * @brief Check if two float arrays are equal within a given epsilon
 * @param a First float array
 * @param b Second float array
 * @param length Length of the arrays
 * @param epsilon Tolerance for equality
 * @return 1 if all corresponding elements are equal within epsilon, 0 otherwise
 */
int array_equals(float* a, float* b, int length, float epsilon);


/**
 * @brief Save particle positions to a CSV file
 * @param filename Name of the output CSV file
 * @param particles Array of particles to save
 * @param num_particles Number of particles
 * @param dim Dimension of the problem
 * @param save_flag If 0, do not save; if non-zero, save to file
 */
void save_particles_csv(const char* filename, const Particle* particles, int num_particles, int dim, int save_flag);



/**
 * @brief Save all particles from all MPI processes to a single CSV file
 * @param filename Name of the output CSV file
 * @param local_particles Array of local particles on this process
 * @param local_num_particles Number of local particles on this process
 * @param dim Dimension of the problem
 * @param save_flag If 0, do not save; if non-zero, save to file
 * @param comm MPI communicator
 */
void save_all_particles_csv(const char* filename, const Particle* local_particles, int local_num_particles, int dim, int save_flag, MPI_Comm comm);

#endif
