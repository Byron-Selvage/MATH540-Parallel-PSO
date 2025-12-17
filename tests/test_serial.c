/**
 * @file test_serial.c
 * @brief Test suite for serial PSO implementation
 * 
 * Checks that the serial PSO implementation is performing
 * as expected on benchmark functions by: 
 * 
 * 1. Validating particles initialize correctly
 * 2. Checking that particle positions and velocities update correctly
 * 3. Ensuring that boundary conditions are respected
 * 4. Verifying that the PSO algorithm converges to known minima
 * 5. Checking reproducibility with fixed random seeds
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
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
 * @brief Test 1: Verify that particle initialization is correct
 * @param testID ID of the test case
 * @return 0 if test passed, 1 if test failed
 */
int testParticleInitialization(int testID) {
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
	
	set_random_seed(42);
    // Initialize particle
	initialize_particle(&particle, &problem);
	
    // Check that positions are within bounds and best position/value are set correctly
	for (int i = 0; i < problem.dim; i++) {
		if (particle.position[i] < problem.lower_bound || particle.position[i] > problem.upper_bound) {
            printf("Test %d Failed: Position initialized out of bounds\n", testID);
            return 1;
		}
		if (particle.best_position[i] != particle.position[i]) {
            printf("Test %d Failed: Best position not initialized to initial position\n", testID);
            return 1;
		}
	}
	
	float expected_value = sphere(particle.position, problem.dim);
	if (!equals(particle.best_value, expected_value, 1e-5f)) {
        printf("Test %d Failed: Best value not initialized correctly\n", testID);
		return 1;
	}
	
    // Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);

    // If we made it here, the test passed
	printf("Test %d: Passed\n", testID);
    return 0;
}

/**
 * @brief Test 2: Check that particle positions and velocities are updated correctly
 * @param testID ID of the test case
 * @return 0 if test passed, 1 if test failed
 */
int testParticleUpdate(int testID) {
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

	set_random_seed(42);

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
		printf("Test %d: Passed\n", testID);
		return 0;
	} else if (!pos_changed && vel_changed) {
        printf("Test %d Failed: Position did not change\n", testID);
        return 1;
    } else {
        printf("Test %d Failed: Velocity did not change\n", testID);
        return 1;
    }
}

/**
 * @brief Test 3: Ensure that boundary conditions are respected
 * @param testID ID of the test case
 * @return 0 if test passed, 1 if test failed
 */
int testBoundaryConditions(int testID) {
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
	
	set_random_seed(42);
	update_particle(&particle, global_best, &problem, &params);
	
    // Check that particle is within bounds
	for (int i = 0; i < problem.dim; i++) {
		if (particle.position[i] < problem.lower_bound || particle.position[i] > problem.upper_bound) {
			printf("Test %d Failed: Particle moved out of bounds\n", testID);
            return 1;
		}
	}
	
    // Clean up
	free(particle.position);
	free(particle.velocity);
	free(particle.best_position);
	free(global_best);
	
	printf("Test %d: Passed\n", testID);
    return 0;
}

/**
 * @brief Test 4: Check PSO convergence on all benchmark functions
 * @param testID ID of the test case
 * @return Number of failed tests (0-5)
 * 
 * Note: This is five tests, one for each benchmark function.
 */
int testConvergence(int testID) {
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
		params.num_particles = 20;
		params.max_iters = 5000;
		params.w = 0.7f;
		params.c1 = 1.5f;
		params.c2 = 1.5f;
		
		float* best_position = (float*)malloc(problem.dim * sizeof(float));
		float best_value;
		
		int result = serial_optimize(&problem, &params, best_position, &best_value, 0);
		
        // Check if optimization was successful
		if (result != 0 || !equals(best_value, tests[i].optimum, 0.1f)) {
            printf("Test %d: %s Optimization Failed. expected %.4f, got %.4f\n", testID, tests[i].name, tests[i].optimum, best_value);
            all_passed = 0;
        }else {
            printf("Test %d: %s Optimization Passed\n", testID, tests[i].name);
        }
		
		free(best_position);
	}
	
    if (all_passed) {
        printf("Test %d: Passed\n", testID);
		return 0;
    } else {
		printf("Test %d: Failed\n", testID);
		return 1;
	}
}

/**
 * @brief Test 5: Check reproducibility with fixed random seeds
 * @param testID ID of the test case
 * @return 0 if test passed, 1 if test failed
 */
int testReproducibility(int testID) {
	// Setup optimization problem
	OptimizationProblem problem;
	problem.func = sphere;
	problem.dim = 2;
    get_function_bounds("Sphere", &problem.lower_bound, &problem.upper_bound);
	
    // Setup PSO parameters
	PSOParams params;
	params.num_particles = 20;
	params.max_iters = 50;
	params.w = 0.7f;
	params.c1 = 1.5f;
	params.c2 = 1.5f;
	
	float* best_position1 = (float*)malloc(problem.dim * sizeof(float));
	float* best_position2 = (float*)malloc(problem.dim * sizeof(float));
	float best_value1, best_value2;
	
	// Run 1
	set_random_seed(999);
	serial_optimize(&problem, &params, best_position1, &best_value1, 0);
	
	// Run 2 with same seed
	set_random_seed(999);
	serial_optimize(&problem, &params, best_position2, &best_value2, 0);
	
	// Check best values are equal
    if (!equals(best_value1, best_value2, 1e-6f)) {
        printf("Test %d Failed: Best values differ\n", testID);
        return 1;
    }

    // Check best positions are equal
    if (!array_equals(best_position1, best_position2, problem.dim, 1e-6f)) {
        printf("Test %d Failed: Best positions differ\n", testID);
        return 1;
    }
	
    // Clean up
	free(best_position1);
	free(best_position2);
	
	printf("Test %d: Passed\n", testID);
    return 0;
}

void particle_position_output_serial(int num_particles) {
    // Example: Sphere function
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

    int result = serial_optimize(&problem, &params, best_position, &best_value, 1);

    if (result == 0) {
        printf("Finished particle_position_output_serial\n");
    } else {
        printf("serial_optimize failed in particle_position_output_serial\n");
    }

    free(best_position);
}

/**
 * @brief Main function to run serial PSO tests
 * 
 * Runs test suite and prints summary of results.
 */
int main(int argc, char** argv){
	int nTestsPassed = 0;
	int nTestsFailed = 0;
	int testID = 0;
	int flag;

	// For if we want to save particle positions for example case
	if (argc > 1 && strcmp(argv[1], "output_positions") == 0) {
		// Get number of particles from command line or default to 1000
		int num_particles = (argc > 2) ? atoi(argv[2]) : 1000;
		particle_position_output_serial(num_particles);
		return 0;
	}

	printf("-----SERIAL PSO TESTS------\n\n");

    flag = testParticleInitialization(testID);
    incrementTestCtr(flag, &nTestsPassed, &nTestsFailed, &testID);
	
	flag = testParticleUpdate(testID);
	incrementTestCtr(flag, &nTestsPassed, &nTestsFailed, &testID);
	
	flag = testBoundaryConditions(testID);
	incrementTestCtr(flag, &nTestsPassed, &nTestsFailed, &testID);
	
	flag = testConvergence(testID);
	incrementTestCtr(flag, &nTestsPassed, &nTestsFailed, &testID);
	
	flag = testReproducibility(testID);
	incrementTestCtr(flag, &nTestsPassed, &nTestsFailed, &testID);
	
	printf("\n----------SUMMARY----------\n");
	printf("Tests passed: %d \n",nTestsPassed);
	printf("Tests failed: %d \n",nTestsFailed);

	return 0;
}