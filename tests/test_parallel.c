/**
 * @file test_parallel.c
 * @brief Test suite for parallel PSO implementation
 * 
 * This test suite validates the parallel PSO implementation using MPI.
 * Tests are organized into unit tests (individual components) and 
 * integration tests (full parallel_optimize function).
 * 
 * Unit Tests (8):
 *   1. Particle Initialization - validates particles initialize within bounds
 *   2. Particle Update - checks position/velocity updates work correctly
 *   3. Boundary Conditions - ensures particles respect domain boundaries
 *   4. Best Position Update - verifies personal best tracking
 *   5. Velocity Bounds - checks velocity clamping behavior
 *   6. Initialization Diversity - ensures different ranks initialize differently
 *   7. MPI Buffer Packing - validates communication buffer format
 *   8. MPI Communication - tests async communication updates global best
 * 
 * Integration Tests (4):
 *   1. Convergence to Optimum Value - tests the algorithm converges to the known optimum value on benchmark functions
 *   2. Convergence to Optimum Point - tests the algorithm converges to the known optimum point on benchmark functions
 *   3. Swarm Size Consistency - checks behavior with different swarm sizes
 *   4. Serial/Parallel Comparison - compares serial and parallel results
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include "../code/parallel_pso.h"
#include "../code/serial_pso.h"
#include "../code/convenience.h"
#include "benchmark_functions.h"

/**
 * @brief Increment test counters based on test result
 * @param flag 0 if test passed, 1 if test failed
 * @param nTestsPassed Pointer to number of tests passed
 * @param nTestsFailed Pointer to number of tests failed
 * @param testID Pointer to current test ID
 */
void incrementTestCtr(int flag, int *nTestsPassed, int *nTestsFailed, int *testID){
	if(flag == 0){
		*nTestsPassed = *nTestsPassed + 1;
	}
	else{
		*nTestsFailed = *nTestsFailed + 1;
	}
	*testID = *testID + 1;
	return;
};

/**
 * @brief Unit Test 1/8: Verify that particle initialization is correct
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testParticleInitialization(int testID, int rank) {
	// Setup optimization problem
	OptimizationProblem problem;
	problem.func = sphere;
	problem.dim = 2;
    get_function_bounds("Sphere", &problem.lower_bound, &problem.upper_bound);
	
    // Initialize particle arrays
	Particle particle;
	particle.position = (float*)malloc(problem.dim * sizeof(float));
	particle.velocity = (float*)malloc(problem.dim * sizeof(float));
	particle.best_position = (float*)malloc(problem.dim * sizeof(float));
	
	set_random_seed(42 + rank);  // Different seed per rank
    // Initialize particle
	initialize_particle(&particle, &problem);
	
    // Check that positions are within bounds and best position/value are set correctly
	for (int i = 0; i < problem.dim; i++) {
		if (particle.position[i] < problem.lower_bound || particle.position[i] > problem.upper_bound) {
			if (rank == 0) printf("Test %d: Failed Position initialized out of bounds\n", testID);
            return 1;
		}
		if (particle.best_position[i] != particle.position[i]) {
			if (rank == 0) printf("Test %d: Failed Best position not initialized to initial position\n", testID);
            return 1;
		}
	}
	
	float expected_value = sphere(particle.position, problem.dim);
	if (!equals(particle.best_value, expected_value, 1e-5f)) {
		if (rank == 0) printf("Test %d: Failed Best value not initialized correctly\n", testID);
		return 1;
	}
	
    // Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);

    // If we made it here, the test passed
    return 0;
}

/**
 * @brief Unit Test 2/8: Check that particle positions and velocities are updated correctly
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testParticleUpdate(int testID, int rank) {
	// Setup optimization problem
	OptimizationProblem problem;
	problem.func = sphere;
	problem.dim = 2;
    get_function_bounds("Sphere", &problem.lower_bound, &problem.upper_bound);
	
    // PSO parameters
	PSOParams params;
	params.w = 0.8f;
	params.c1 = 1.5f;
	params.c2 = 1.5f;
	
    // Initialize particle
	Particle particle;
	particle.position = (float*)malloc(problem.dim * sizeof(float));
	particle.velocity = (float*)malloc(problem.dim * sizeof(float));
	particle.best_position = (float*)malloc(problem.dim * sizeof(float));
	
	// Set initial state
	particle.position[0] = 2.0f;
	particle.position[1] = 2.0f;
	particle.velocity[0] = 1.0f;
	particle.velocity[1] = -1.0f;
	particle.best_position[0] = 4.0f;
	particle.best_position[1] = 4.0f;
	particle.best_value = sphere(particle.best_position, problem.dim);
	float* global_best = (float*)malloc(problem.dim * sizeof(float));
	global_best[0] = 0.0f;
	global_best[1] = 0.0f;
	
    // Record old position and velocity
	float old_pos_0 = particle.position[0];
	float old_pos_1 = particle.position[1];
    float old_vel_0 = particle.velocity[0];
    float old_vel_1 = particle.velocity[1];

	set_random_seed(42 + rank);

    // Update particle
	update_particle(&particle, global_best, &problem, &params);
	
	// Position changed?
    int pos_changed = (particle.position[0] != old_pos_0 || particle.position[1] != old_pos_1);

    // Velocity changed?
    int vel_changed = (particle.velocity[0] != old_vel_0 || particle.velocity[1] != old_vel_1);
	
    // Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);
	free(global_best);
	
    // Output result
	if (pos_changed && vel_changed) {
		return 0;
	} else if (!pos_changed && vel_changed) {
		if (rank == 0) printf("Test %d Failed: Position did not change\n", testID);
        return 1;
    } else {
		if (rank == 0) printf("Test %d Failed: Velocity did not change\n", testID);
        return 1;
    }
}

/**
 * @brief Unit Test 3/8: Ensure that boundary conditions are respected
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testBoundaryConditions(int testID, int rank) {
	// Setup optimization problem
	OptimizationProblem problem;
	problem.func = sphere;
	problem.dim = 2;
    get_function_bounds("Sphere", &problem.lower_bound, &problem.upper_bound);
	
    // PSO parameters
	PSOParams params;
	params.w = 0.8f;
	params.c1 = 1.5f;
	params.c2 = 1.5f;
	
    // Initialize particle
	Particle particle;
	particle.position = (float*)malloc(problem.dim * sizeof(float));
	particle.velocity = (float*)malloc(problem.dim * sizeof(float));
	particle.best_position = (float*)malloc(problem.dim * sizeof(float));
    float* global_best = (float*)malloc(problem.dim * sizeof(float));
	
	// Set particle near boundary with high velocity
	for (int i = 0; i < problem.dim; i++) {
		particle.position[i] = problem.upper_bound - 0.5f;
		particle.velocity[i] = 5.0f;

        // By setting particle best position and global best to current position,
        // We ensure that the particle will (attempt) to move out of bounds
		particle.best_position[i] = particle.position[i];
        global_best[i] = particle.position[i];
	}
	particle.best_value = sphere(particle.position, problem.dim);
	
	set_random_seed(42 + rank);
	update_particle(&particle, global_best, &problem, &params);
	
    // Check that particle is within bounds
	for (int i = 0; i < problem.dim; i++) {
		if (particle.position[i] < problem.lower_bound || particle.position[i] > problem.upper_bound) {
			if (rank == 0) printf("Test %d: Failed Particle moved out of bounds\n", testID);
            return 1;
		}
	}
	
    // Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);
	free(global_best);
	
	return 0;
}

/**
 * @brief Unit Test 4/8: Ensure best position and value update correctly
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testBestPositionUpdate(int testID, int rank) {
	// Setup optimization problem
	OptimizationProblem problem;
	problem.func = sphere;
	problem.dim = 2;
    get_function_bounds("Sphere", &problem.lower_bound, &problem.upper_bound);
	
    // PSO parameters
	PSOParams params;
	params.w = 0.8f;
	params.c1 = 1.5f;
	params.c2 = 1.5f;
	
    // Initialize particle
	Particle particle;
	particle.position = (float*)malloc(problem.dim * sizeof(float));
	particle.velocity = (float*)malloc(problem.dim * sizeof(float));
	particle.best_position = (float*)malloc(problem.dim * sizeof(float));
	
	// Set initial state
	particle.position[0] = 2.0f;
	particle.position[1] = 2.0f;
	particle.velocity[0] = -1.0f;
	particle.velocity[1] = -1.0f;
	particle.best_position[0] = 1.0f;
	particle.best_position[1] = 1.0f;
	particle.best_value = sphere(particle.best_position, problem.dim);
	float* original_position = (float*)malloc(problem.dim * sizeof(float));
	original_position[0] = particle.position[0];
	original_position[1] = particle.position[1];
	float original_best_value = particle.best_value;
	float* global_best = (float*)malloc(problem.dim * sizeof(float));
	global_best[0] = 0.0f;
	global_best[1] = 0.0f;

	// Set random seed
	set_random_seed(42 + rank);

	// Update particle
	float iters = 0;
	while ((sphere(particle.position, problem.dim) > original_best_value) && (iters < 1000)) {
		update_particle(&particle, global_best, &problem, &params);
		iters++;
	}

	if (iters >= 1000) {
		if (rank == 0) printf("Test %d: Failed Particle did not converge to better position\n", testID);
		return 1;
	}

	if (particle.best_value >= original_best_value) {
		if (rank == 0) printf("Test %d: Failed Best value did not improve\n", testID);
		return 1;
	}

	if (array_equals(original_position, particle.best_position, problem.dim, 1e-2)) {
		if (rank == 0) printf("Test %d: Failed Best position not updated correctly\n", testID);
		return 1;
	}

	// Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);
	free(global_best);

	return 0;
}

/**
 * @brief Unit Test 5/8: Ensure particle velocity is bounded
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testVelocityBounds(int testID, int rank) {
	// Setup optimization problem
	OptimizationProblem problem;
	problem.func = sphere;
	problem.dim = 2;
    get_function_bounds("Sphere", &problem.lower_bound, &problem.upper_bound);
	
    // PSO parameters
	PSOParams params;
	params.w = 0.8f;
	params.c1 = 1.5f;
	params.c2 = 1.5f;
	
    // Initialize particle
	Particle particle;
	particle.position = (float*)malloc(problem.dim * sizeof(float));
	particle.velocity = (float*)malloc(problem.dim * sizeof(float));
	particle.best_position = (float*)malloc(problem.dim * sizeof(float));
	
	// Set initial state
	particle.position[0] = 2.0f;
	particle.position[1] = 2.0f;
	particle.best_position[0] = 1.0f;
	particle.best_position[1] = 1.0f;

	float* global_best = (float*)malloc(problem.dim * sizeof(float));
	global_best[0] = 0.0f;
	global_best[1] = 0.0f;

	// Absurd initial velocity
	// Update should set velocity much smaller
	particle.velocity[0] = -10.0f;
	particle.velocity[1] = -10.0f;

	// Set random seed
	set_random_seed(42 + rank);

	// Update particle
	update_particle(&particle, global_best, &problem, &params);
	
	// Check that velocities are within bounds
	for (int i = 0; i < problem.dim; i++) {
		if (fabs(particle.velocity[i]) > (problem.upper_bound - problem.lower_bound)) {
			if (rank == 0) printf("Test %d: Failed Velocity out of bounds\n", testID);
			return 1;
		}
	}

	// Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);
	free(global_best);

	return 0;
}

/**
 * @brief Unit Test 6/8: Ensure processes initialize particles to different positions
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testParticleInitializationDiversity(int testID, int rank) {
	// Setup optimization problem
	OptimizationProblem problem;
	problem.func = sphere;
	problem.dim = 2;
    get_function_bounds("Sphere", &problem.lower_bound, &problem.upper_bound);
	
    // Initialize particle arrays
	Particle particle;
	particle.position = (float*)malloc(problem.dim * sizeof(float));
	particle.velocity = (float*)malloc(problem.dim * sizeof(float));
	particle.best_position = (float*)malloc(problem.dim * sizeof(float));
	
	// Set seed
	set_random_seed(42 + rank);

	// Initialize particle
	initialize_particle(&particle, &problem);
	
	// Get MPI size
	int size;
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	
	// Gather all positions to rank 0
	float* all_positions = NULL;
	if (rank == 0) {
		all_positions = (float*)malloc(size * problem.dim * sizeof(float));
	}
	
	MPI_Gather(particle.position, problem.dim, MPI_FLOAT, all_positions, problem.dim, MPI_FLOAT, 0, MPI_COMM_WORLD);
	
	int test_passed = 1;
	
	// Rank 0 performs check
	if (rank == 0) {
		// Check that no two ranks have identical positions
		for (int i = 0; i < size; i++) {
			for (int j = i + 1; j < size; j++) {
				if (array_equals(&all_positions[i * problem.dim], 
				                 &all_positions[j * problem.dim], 
				                 problem.dim, 1e-6f)) {
					printf("Test %d: Failed Ranks %d and %d have identical initial positions\n", testID, i, j);
					test_passed = 0;
					break;
				}
			}
			if (!test_passed) break;
		}
		
		free(all_positions);
	}
	
    // Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);

	if (test_passed == 1) {
		return 0;
	} else {
		return 1;
	}
}

/**
 * @brief Unit Test 7/8: Check MPI Communication buffer packing and unpacking
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testMPIBufferPacking(int testID, int rank) {
	int dim = 3;
	float test_value = 42.5f;
	float test_position[3] = {1.0f, 2.0f, 3.0f};
	
	// Allocate buffer (format: [value, pos[0], pos[1], ..., pos[dim-1]])
	float* buffer = (float*)malloc((dim + 1) * sizeof(float));
	
	// Pack data into buffer
	buffer[0] = test_value;
	memcpy(&buffer[1], test_position, dim * sizeof(float));
	
	// Verify packing
	if (!equals(buffer[0], test_value, 1e-6f)) {
		if (rank == 0) printf("Test %d: Failed Value not packed correctly\n", testID);
		free(buffer);
		return 1;
	}
	
	for (int i = 0; i < dim; i++) {
		if (!equals(buffer[i + 1], test_position[i], 1e-6f)) {
			if (rank == 0) printf("Test %d: Failed Position dimension %d not packed correctly\n", testID, i);
			free(buffer);
			return 1;
		}
	}
	
	// Simulate unpacking
	float unpacked_value = buffer[0];
	float unpacked_position[3];
	memcpy(unpacked_position, &buffer[1], dim * sizeof(float));
	
	// Verify unpacking
	if (!equals(unpacked_value, test_value, 1e-6f)) {
		if (rank == 0) printf("Test %d: Failed Value not unpacked correctly\n", testID);
		free(buffer);
		return 1;
	}
	
	if (!array_equals(unpacked_position, test_position, dim, 1e-6f)) {
		if (rank == 0) printf("Test %d: Failed Position not unpacked correctly\n", testID);
		free(buffer);
		return 1;
	}
	
	free(buffer);
	
	return 0;
}

/**
 * @brief Unit Test 8/8: Ensure MPI communication updates global best correctly
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testMPICommunicationGlobalBest(int testID, int rank) {
	int dim = 2;
	int size;
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	
	// Each rank starts with its own "best" solution
	// Rank 0 has the true global best (value = 0.0)
	float global_best_value = (float)rank;
	float* global_best_position = (float*)malloc(dim * sizeof(float));
	
	for (int i = 0; i < dim; i++) {
		global_best_position[i] = (float)rank;
	}
	
	// Each rank broadcasts its solution
	float* send_buffer = (float*)malloc((dim + 1) * sizeof(float));
	broadcast_best(global_best_position, global_best_value, dim, rank, send_buffer);

	// Make sure all ranks send before continuing
	MPI_Barrier(MPI_COMM_WORLD);
	
	// Each rank receives updates
	int updates = receive_best(global_best_position, &global_best_value, dim, rank, size);
	
	// Check that all ranks converged to the global best (value = 0.0 from rank 0)
	if (!equals(global_best_value, 0.0f, 1e-6f)) {
		printf("Test %d: Failed Rank %d did not receive global best value (got %.4f, expected 0.0)\n", testID, rank, global_best_value);
		free(global_best_position);
		free(send_buffer);
		return 1;
	}
	
	// Check that position was updated correctly
	for (int i = 0; i < dim; i++) {
		if (!equals(global_best_position[i], 0.0f, 1e-6f)) {
			printf("Test %d: Failed Global best position not updated correctly on rank %d\n", testID, rank);
			free(global_best_position);
			free(send_buffer);
			return 1;
		}
	}
	
	free(global_best_position);
	free(send_buffer);
	
	return 0;
}

/**
 * @brief Integration Test 1/4: Check PSO convergence to the optimum value on all benchmark functions
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return Number of failed tests (0-5)
 * 
 * Note: This is five tests, one for each benchmark function.
 */
int testConvergenceToOptimumValue(int testID, int rank) {
	// Test configuration for each benchmark function
	typedef struct {
		const char* name;
		ObjectiveFunction func;
		int dim;
        float optimum;
	} TestConfig;
	
	TestConfig tests[] = {
		{"Sphere", sphere, 4, 0.0f},
		{"Rastrigin", rastrigin, 2, 0.0f},
		{"Ackley", ackley, 4, 0.0f},
		{"Rosenbrock", rosenbrock, 3, 0.0f},
		{"Styblinski-Tang", styblinski_tang, 2, -78.33198f}
	};
	
	int all_passed = 1;
	
	for (int i = 0; i < 5; i++) {
		// Reset seed for each function
		set_random_seed(42 + i);
		
		OptimizationProblem problem;
		problem.func = tests[i].func;
		problem.dim = tests[i].dim;
        get_function_bounds(tests[i].name, &problem.lower_bound, &problem.upper_bound);
		
		PSOParams params;
		params.num_particles = 40;
		params.max_iters = 100000;
		params.w = 0.7f;
		params.c1 = 1.5f;
		params.c2 = 1.5f;
		
		float* best_position = (float*)malloc(problem.dim * sizeof(float));
		float best_value;
		
		int result = parallel_optimize(&problem, &params, best_position, &best_value, 0);
		
        // Check if optimization was successful
		if (result != 0 || !equals(best_value, tests[i].optimum, 0.1f)) {
			if (rank == 0) printf("Test %d: %s Optimization Failed. expected %.4f, got %.4f\n", testID, tests[i].name, tests[i].optimum, best_value);
            all_passed = 0;
        }
		
		free(best_position);
	}
	
    return all_passed ? 0 : 1;
}

/**
 * @brief Integration Test 2/4: Check PSO convergence to the known optimum point on all benchmark functions
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return Number of failed tests (0-5)
 */
int testConvergenceToOptimumPoint(int testID, int rank){
	// Test configuration for each benchmark function
	typedef struct {
		const char* name;
		ObjectiveFunction func;
		int dim;
        float* optimum;
	} TestConfig;
	
	TestConfig tests[] = {
		{"Sphere", sphere, 4, (float[]){0.0f, 0.0f, 0.0f, 0.0f}},
		{"Rastrigin", rastrigin, 2, (float[]){0.0f, 0.0f}},
		{"Ackley", ackley, 4, (float[]){0.0f, 0.0f, 0.0f, 0.0f}},
		{"Rosenbrock", rosenbrock, 3, (float[]){1.0f, 1.0f, 1.0f}},
		{"Styblinski-Tang", styblinski_tang, 2, (float[]){-2.903534f, -2.903534f}}
	};
	
	int all_passed = 1;
	
	for (int i = 0; i < 5; i++) {
		// Reset seed for each function
		set_random_seed(42 + i);
		
		OptimizationProblem problem;
		problem.func = tests[i].func;
		problem.dim = tests[i].dim;
        get_function_bounds(tests[i].name, &problem.lower_bound, &problem.upper_bound);
		
		PSOParams params;
		params.num_particles = 40;
		params.max_iters = 100000;
		params.w = 0.7f;
		params.c1 = 1.5f;
		params.c2 = 1.5f;
		
		float* best_position = (float*)malloc(problem.dim * sizeof(float));
		float best_value;
		
		int result = parallel_optimize(&problem, &params, best_position, &best_value, 0);
		
        // Check if optimization was successful
		if (result != 0 || !array_equals(best_position, tests[i].optimum, problem.dim, 0.1f)) {
			if (rank == 0) printf("Test %d: %s Optimization Failed\n", testID, tests[i].name);
            all_passed = 0;
        }
		
		free(best_position);
	}
	
    return all_passed ? 0 : 1;
}

/**
 * @brief Integration Test 3.4: Check PSO convergence is consistent with different swarm sizes
 * @param testID ID of the test case
 * @param rank MPI process rank
 */
int testSwarmSizeConsistency(int testID, int rank){
	// Test configuration for each benchmark function
	typedef struct {
		const char* name;
		ObjectiveFunction func;
		int dim;
	} TestConfig;
	
	TestConfig tests[] = {
		{"Sphere", sphere, 4},
		{"Ackley", ackley, 2},
		{"Rosenbrock", rosenbrock, 2},
		{"Styblinski-Tang", styblinski_tang, 2}
	};
	
	int all_passed = 1;
	
	for (int i = 0; i < 4; i++) {
		// Reset seed for each benchmark function
		set_random_seed(42 + i);
		
		// Setup optimization problem
		OptimizationProblem problem;
		problem.func = tests[i].func;
		problem.dim = tests[i].dim;
        get_function_bounds(tests[i].name, &problem.lower_bound, &problem.upper_bound);
		
		// Setup PSO parameters
		PSOParams params;
		params.max_iters = 100000;
		params.w = 0.7f;
		params.c1 = 1.5f;
		params.c2 = 1.5f;
		
		float* best_position = (float*)malloc(problem.dim * sizeof(float));

		int swarm_sizes[] = {32, 40, 52, 60};
		float* best_values = (float*)malloc(4 * sizeof(float));

		// Solve with different swarm sizes
		for (int j = 0; j < 4; j++) {
			params.num_particles = swarm_sizes[j];
			int result = parallel_optimize(&problem, &params, best_position, &best_values[j], 0);
			if (result != 0) {
				if (rank == 0) printf("Test %d: Failed Swarm size %d failed\n", testID, swarm_sizes[j]);
				all_passed = 0;
				break;
			}
		}
		
		// Check that all best values are equivalent
		for (int j = 0; j < 4; j++) {
			if (!equals(best_values[j], best_values[0], 0.1f)) {
				if (rank == 0) printf("Test %d: Failed Swarm size %d did not converge to same value as size %d on %s\n", testID, swarm_sizes[j], swarm_sizes[0], tests[i].name);
				all_passed = 0;
				break;
			}
		}
		
		free(best_position);
		free(best_values);
	}
	
    return all_passed ? 0 : 1;
}

/**
 * @brief Integration Test 4/4: Compare serial and parallel PSO results
 * @param testID ID of the test case
 * @param rank MPI process rank
 */
int testSerialParallelComparison(int testID, int rank){
	// Test configuration for each benchmark function
	typedef struct {
		const char* name;
		ObjectiveFunction func;
		int dim;
	} TestConfig;
	
	TestConfig tests[] = {
		{"Sphere", sphere, 4},
		{"Rastrigin", rastrigin, 2},
		{"Ackley", ackley, 4},
		{"Rosenbrock", rosenbrock, 3},
		{"Styblinski-Tang", styblinski_tang, 2}
	};

	// Setup PSO parameters
	PSOParams params;
	params.max_iters = 100000;
	params.num_particles = 100;
	params.w = 0.7f;
	params.c1 = 1.5f;
	params.c2 = 1.5f;
	
	int all_passed = 1;
	
	for (int i = 0; i < 5; i++) {
		// Reset seed for each benchmark function
		set_random_seed(42 + i);
		
		// Setup optimization problem
		OptimizationProblem problem;
		problem.func = tests[i].func;
		problem.dim = tests[i].dim;
        get_function_bounds(tests[i].name, &problem.lower_bound, &problem.upper_bound);
		
		float* serial_best_position = (float*)malloc(problem.dim * sizeof(float));
		float* parallel_best_position = (float*)malloc(problem.dim * sizeof(float));

		float serial_best_value, parallel_best_value;

		// Solve with serial
		int resultS = serial_optimize(&problem, &params, serial_best_position, &serial_best_value, 0);

		// Solve with parallel
		int resultP = parallel_optimize(&problem, &params, parallel_best_position, &parallel_best_value, 0);

		// Check that both solutions are equivalent
		if (resultS != 0 || resultP != 0){
			if (rank == 0) printf("Test %d: Failed Optimization failed for %s\n", testID, tests[i].name);
			all_passed = 0;
		} else if (!equals(serial_best_value, parallel_best_value, 1e-3f)) {
			if (rank == 0) printf("Test %d: Failed Serial and parallel optimum value differs for %s\n", testID, tests[i].name);
			all_passed = 0;
		} else if (!array_equals(serial_best_position, parallel_best_position, problem.dim, 1e-3f)) {
			if (rank == 0) printf("Test %d: Failed Serial and parallel optimum positions differ for %s\n", testID, tests[i].name);
			all_passed = 0;
		}
		
		// Clean up
		free(serial_best_position);
		free(parallel_best_position);
	}
	
    return all_passed ? 0 : 1;
}

/**
 * @brief Timing test for parallel_optimize (for strong and weak scalability)
 * @param rank MPI rank
 * @param num_particles Number of particles (for weak/strong scaling)
 * @param dim Problem dimension 
 */
void timingTestParallelOptimize(int rank, int num_particles) {

	int size;
	MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Example: Sphere function
    OptimizationProblem problem;
    problem.func = sphere;
    problem.dim = 4;
    get_function_bounds("Sphere", &problem.lower_bound, &problem.upper_bound);

    PSOParams params;
    params.num_particles = num_particles;
    params.max_iters = 1000; 
    params.w = 0.7f;
    params.c1 = 1.5f;
    params.c2 = 1.5f;

    float* best_position = (float*)malloc(problem.dim * sizeof(float));
    float best_value;

    MPI_Barrier(MPI_COMM_WORLD); // Synchronize before timing
    double t0 = MPI_Wtime();

    int result = parallel_optimize(&problem, &params, best_position, &best_value, 0);

    MPI_Barrier(MPI_COMM_WORLD); // Synchronize after timing
    double t1 = MPI_Wtime();

    if (rank == 0) {
        if (result == 0) {
            printf("[TIMING] dim=%d, particles=%d, iters=%d, best_value=%f\n",
                problem.dim, params.num_particles, params.max_iters, best_value);
            printf("[TIMING] time=%f sec\n for %d ranks\n", t1 - t0, size);
        } else {
            printf("[TIMING] parallel_optimize failed!\n");
        }
    }

    free(best_position);
}

/**
 * @brief Timing test for parallel_optimize (for strong and weak scalability)
 * @param rank MPI rank
 * @param num_particles Number of particles (for weak/strong scaling)
 * @param dim Problem dimension 
 */
void particle_position_output(int rank, int num_particles) {

	int size;
	MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Example: Ackley function
    OptimizationProblem problem;
    problem.func = ackley;
    problem.dim = 2;
    get_function_bounds("Ackley", &problem.lower_bound, &problem.upper_bound);

    PSOParams params;
    params.num_particles = num_particles;
    params.max_iters = 1000; 
    params.w = 0.7f;
    params.c1 = 1.5f;
    params.c2 = 1.5f;

    float* best_position = (float*)malloc(problem.dim * sizeof(float));
    float best_value;

    int result = parallel_optimize(&problem, &params, best_position, &best_value, 1);

	printf("Finished particle_position_output");


    free(best_position);
}

/**
 * @brief Main function to run parallel PSO tests
 * 
 * Runs test suite and prints summary of results.
 */
int main(int argc, char** argv){
	// Initialize MPI
	MPI_Init(&argc, &argv);
	
	int rank, size;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);

    // For running timing tests
    if (argc > 1 && strcmp(argv[1], "timing") == 0) {
        // Get number of particles from command line or default to 1000
        int num_particles = (argc > 2) ? atoi(argv[2]) : 1000;
        timingTestParallelOptimize(rank, num_particles);
        MPI_Finalize();
        return 0;
    }

	// For if we want to save particle positions for example case
	if (argc > 1 && strcmp(argv[1], "output_positions") == 0) {
		// Get number of particles from command line or default to 1000
		int num_particles = (argc > 2) ? atoi(argv[2]) : 1000;
		particle_position_output(rank, num_particles);
		MPI_Finalize();
		return 0;
	}

	
	
	int nTestsPassed = 0;
	int nTestsFailed = 0;
	int unitTestsPassed = 0;
	int unitTestsFailed = 0;
	int integrationTestsPassed = 0;
	int integrationTestsFailed = 0;
	int testID = 0;
	int flag, global_flag;

	if (rank == 0) printf("-----PARALLEL PSO TESTS------\n\n");
	
	// Unit Tests
	if (rank == 0) printf("--- Unit Tests ---\n");
	
    flag = testParticleInitialization(testID, rank);
	// Get max flag value across all processes
	// This checks if ANY process failed the test
    MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	}
	
	flag = testParticleUpdate(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	}
	
	flag = testBoundaryConditions(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	}

	flag = testBestPositionUpdate(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	}
	
	flag = testVelocityBounds(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	}
	
	flag = testParticleInitializationDiversity(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	}
	
	flag = testMPIBufferPacking(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	}
	
	flag = testMPICommunicationGlobalBest(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	}
	

	// Integration Tests
	if (rank == 0) printf("\n--- Integration Tests ---\n");
	testID = 0;
	
	flag = testConvergenceToOptimumValue(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &integrationTestsPassed, &integrationTestsFailed, &testID);
	}

	flag = testConvergenceToOptimumPoint(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &integrationTestsPassed, &integrationTestsFailed, &testID);
	}

	flag = testSwarmSizeConsistency(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &integrationTestsPassed, &integrationTestsFailed, &testID);
	}

	flag = testSerialParallelComparison(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) {
		if (global_flag == 0) printf("Test %d: Passed\n", testID);
		else printf("Test %d: Failed\n", testID);
		incrementTestCtr(global_flag, &integrationTestsPassed, &integrationTestsFailed, &testID);
	}


	// Overall results
	nTestsPassed = unitTestsPassed + integrationTestsPassed;
	nTestsFailed = unitTestsFailed + integrationTestsFailed;
	
	if (rank == 0) {
		printf("\n----------SUMMARY----------\n");
		printf("Unit tests passed: %d \n", unitTestsPassed);
		printf("Unit tests failed: %d \n", unitTestsFailed);
		printf("Integration tests passed: %d \n", integrationTestsPassed);
		printf("Integration tests failed: %d \n", integrationTestsFailed);
		printf("Total tests passed: %d \n", nTestsPassed);
		printf("Total tests failed: %d \n\n", nTestsFailed);
	}

	// Finalize MPI
	MPI_Finalize();
	return 0;
}
