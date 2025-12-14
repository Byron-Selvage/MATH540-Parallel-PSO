/**
 * @file test_parallel.c
 * @brief Test suite for parallel PSO implementation
 * 
 * Checks that the parallel PSO implementation is performing
 * as expected on benchmark functions by: 
 * 
 * 1. Validating particles initialize correctly
 * 2. Checking that particle positions and velocities update correctly
 * 3. Ensuring that boundary conditions are respected
 * 4. Verifying that the PSO algorithm converges to known minima
 */
#include <stdio.h>
#include <stdlib.h>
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
			if (rank == 0) printf("Test %d Failed: Position initialized out of bounds\n", testID);
            return 1;
		}
		if (particle.best_position[i] != particle.position[i]) {
			if (rank == 0) printf("Test %d Failed: Best position not initialized to initial position\n", testID);
            return 1;
		}
	}
	
	float expected_value = sphere(particle.position, problem.dim);
	if (!equals(particle.best_value, expected_value, 1e-5f)) {
		if (rank == 0) printf("Test %d Failed: Best value not initialized correctly\n", testID);
		return 1;
	}
	
    // Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);

    // If we made it here, the test passed
	if (rank == 0) printf("Test %d: Passed\n", testID);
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
		if (rank == 0) printf("Test %d: Passed\n", testID);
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
			if (rank == 0) printf("Test %d Failed: Particle moved out of bounds\n", testID);
            return 1;
		}
	}
	
    // Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);
	free(global_best);
	
	if (rank == 0) printf("Test %d: Passed\n", testID);
    return 0;
}

/**
 * @brief Unit Test 4/8: Ensure best position and value update correctly
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testBestPositionUpdate(int testID, int rank) {
	// TODO: Implement best position and value update test
	return 0;
}

/**
 * @brief Unit Test 5/8: Ensure particle velocity is bounded
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testVelocityBounds(int testID, int rank) {
	// TODO: Implement velocity bounds test
	return 0;
}

/**
 * @brief Unit Test 6/8: Ensure processes initialize particles to different positions
 * @param testID ID of the test case
 * @return 0 if test passed, 1 if test failed
 */
int testParticleInitializationDiversity(int testID, int rank) {
	// TODO: Implement particle initialization diversity test
	return 0;
}

/**
 * @brief Unit Test 7/8: Check MPI Communication buffer packing and unpacking
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testMPIBufferPacking(int testID, int rank) {
	// TODO: Implement MPI buffer packing and unpacking test
	return 0;
}

/**
 * @brief Unit Test 8/8: Ensure MPI communication updates global best correctly
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return 0 if test passed, 1 if test failed
 */
int testMPICommunicationGlobalBest(int testID, int rank) {
	// TODO: Implement MPI communication global best test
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
	// Test configuration for each function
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
		
		int result = parallel_optimize(&problem, &params, best_position, &best_value);
		
        // Check if optimization was successful
		if (result != 0 || !equals(best_value, tests[i].optimum, 0.1f)) {
			if (rank == 0) printf("Test %d: %s Optimization Failed. expected %.4f, got %.4f\n", testID, tests[i].name, tests[i].optimum, best_value);
            all_passed = 0;
        } else {
			if (rank == 0) printf("Test %d: %s Optimization Passed\n", testID, tests[i].name);
        }
		
		free(best_position);
	}
	
    if (all_passed) {
		if (rank == 0) printf("Test %d: Passed\n", testID);
		return 0;
    } else {
		if (rank == 0) printf("Test %d: Failed\n", testID);
		return 1;
	}
}

/**
 * @brief Integration Test 2/4: Check PSO convergence to the known optimum point on all benchmark functions
 * @param testID ID of the test case
 * @param rank MPI process rank
 * @return Number of failed tests (0-5)
 */
int testConvergenceToOptimumPoint(int testID, int rank){
	// TODO: Implement convergence to optimum point test
	// This should be almost identical to testConvergenceToOptimumValue
	// but check if the best position is close to the known optimum point
	// (rather than falling into a local min with a close value to the true optimum val)
	return 0;
}

/**
 * @brief Integration Test 3.4: Check PSO convergence is consistent with different swarm sizes
 * @param testID ID of the test case
 * @param rank MPI process rank
 */
int testSwarmSizeConsistency(int testID, int rank){
	// TODO: Implement swarm size consistency test
	return 0;
}

/**
 * @brief Integration Test 4/4: Compare serial and parallel PSO results
 * @param testID ID of the test case
 * @param rank MPI process rank
 */
int testSerialParallelComparison(int testID, int rank){
	// TODO: Implement serial and parallel PSO comparison
	return 0;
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
    if (rank == 0) incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	
	flag = testParticleUpdate(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	
	flag = testBoundaryConditions(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) incrementTestCtr(global_flag, &unitTestsPassed, &unitTestsFailed, &testID);
	


	// Integration Tests
	if (rank == 0) printf("\n--- Integration Tests ---\n");
	testID = 0;
	
	flag = testConvergenceToOptimumValue(testID, rank);
	MPI_Allreduce(&flag, &global_flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if (rank == 0) incrementTestCtr(global_flag, &integrationTestsPassed, &integrationTestsFailed, &testID);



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
		printf("Total tests failed: %d \n", nTestsFailed);
	}

	// Finalize MPI
	MPI_Finalize();
	return 0;
}
