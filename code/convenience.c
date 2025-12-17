/**
 * @file convenience.c
 * @brief Implementation of convenience functions for PSO and tests
 */
#include "convenience.h"
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <mpi.h>


/**
 * @brief Set the random seed for reproducible results
 * @param seed The seed value for the random number generator
 * 
 * Note: This is kinda a pointless wrapper around srand, but it makes it easier
 *       to follow what is happening when writing tests.
 */
void set_random_seed(unsigned int seed) {
    srand(seed);
}

/**
 * @brief Generate a random float between 0 and 1
 * @return Random float in [0, 1]
 * 
 * Note: Like the seed fxn, this is basically just improving readability.
 */
float rand_float() {
    return (float)rand() / (float)RAND_MAX;
}

/**
 * @brief Check if two floats are equal within a given epsilon
 * @param a First float
 * @param b Second float
 * @param epsilon Tolerance for equality
 * @return 1 if |a - b| < epsilon, 0 otherwise
 * 
 * Note: Again, just for readability.
 */
int equals(float a, float b, float epsilon){
    return fabsf(a - b) < epsilon;
}

/**
 * @brief Check if two float arrays are equal within a given epsilon
 * @param a First float array
 * @param b Second float array
 * @param length Length of the arrays
 * @param epsilon Tolerance for equality
 * @return 1 if all corresponding elements are equal within epsilon, 0 otherwise
 * 
 * Note: This ones actually helpful.
 */
int array_equals(float* a, float* b, int length, float epsilon) {
    for (int i = 0; i < length; i++) {
        if (equals(a[i], b[i], epsilon) == 0) {
            return 0;
        }
    }
    return 1;
}


/**
 * @brief Save particle positions to a CSV file
 * @param filename Name of the output CSV file
 * @param particles Array of particles to save
 * @param num_particles Number of particles
 * @param dim Dimension of the problem
 * @param save_flag If 1, save the file; if 0, do nothing
 */
void save_particles_csv(const char* base_filename, const Particle* particles, int num_particles, int dim, int save_flag) {
    if (!save_flag) return;

    // Always use the writeup/particle_pos_data directory
    char filename[256];
    snprintf(filename, sizeof(filename), "writeup/particle_pos_data/%s", base_filename);

    FILE* f = fopen(filename, "w");
    if (!f) return;
    for (int i = 0; i < num_particles; i++) {
        fprintf(f, "%d", i + 1);
        for (int d = 0; d < dim; d++) {
            fprintf(f, ",%f", particles[i].position[d]);
        }
        fprintf(f, "\n");
    }
    fclose(f);

    printf("Saved particle positions to %s\n", filename);
}

/**
 * @brief Save particle positions to a CSV file
 * @param filename Name of the output CSV file
 * @param particles Array of particles to save
 * @param num_particles Number of particles
 * @param dim Dimension of the problem
 * @param save_flag If 1, save the file; if 0, do nothing
 */
void save_all_particles_csv(const char* base_filename, const Particle* local_particles, int local_num_particles, int dim, int save_flag, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    // Always use the writeup/particle_pos_data directory
    char filename[256];
    snprintf(filename, sizeof(filename), "writeup/particle_pos_data/%s", base_filename);

    // Gather number of particles from each rank
    int* all_counts = NULL;
    int* displs = NULL;
    int local_count = local_num_particles * dim;
    if (rank == 0) {
        all_counts = (int*)malloc(size * sizeof(int));
        displs = (int*)malloc(size * sizeof(int));
    }
    int local_particles_count = local_num_particles;
    MPI_Gather(&local_particles_count, 1, MPI_INT, all_counts, 1, MPI_INT, 0, comm);

    // Compute displacements and total count
    int total_particles = 0;
    if (rank == 0) {
        displs[0] = 0;
        for (int i = 0; i < size; i++) {
            if (i > 0) displs[i] = displs[i-1] + all_counts[i-1] * dim;
            total_particles += all_counts[i];
        }
    }

    // Prepare local buffer
    float* local_buffer = (float*)malloc(local_num_particles * dim * sizeof(float));
    for (int i = 0; i < local_num_particles; i++) {
        memcpy(&local_buffer[i * dim], local_particles[i].position, dim * sizeof(float));
    }

    // Prepare receive buffer on root
    float* all_particles = NULL;
    if (rank == 0) {
        all_particles = (float*)malloc(total_particles * dim * sizeof(float));
    }

    // Gather all particle positions
    int* recvcounts = NULL;
    if (rank == 0) {
        recvcounts = (int*)malloc(size * sizeof(int));
        for (int i = 0; i < size; i++) recvcounts[i] = all_counts[i] * dim;
    }
    MPI_Gatherv(local_buffer, local_num_particles * dim, MPI_FLOAT,
                all_particles, recvcounts, displs, MPI_FLOAT,
                0, comm);

    // Write to CSV on root
    if (rank == 0 && save_flag) {
        FILE* f = fopen(filename, "w");
        int idx = 0;
        for (int r = 0; r < size; r++) {
            for (int i = 0; i < all_counts[r]; i++) {
                fprintf(f, "%d", idx + 1);
                for (int d = 0; d < dim; d++) {
                    fprintf(f, ",%f", all_particles[displs[r] + i * dim + d]);
                }
                fprintf(f, "\n");
                idx++;
            }
        }
        fclose(f);
        printf("Saved all particle positions to %s\n", filename);
    }

    // Cleanup
    free(local_buffer);
    if (rank == 0) {
        free(all_particles);
        free(all_counts);
        free(displs);
        free(recvcounts);
    }
}