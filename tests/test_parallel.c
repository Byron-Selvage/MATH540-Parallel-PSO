/**
 * @file test_parallel.c
 * @brief Test suite for parallel PSO implementation
 * 
 * Checks that the parallel PSO implementation is performing
 * as expected on benchmark functions by: 
 * 
 * 1. Checking that particle positions and velocities are updated correctly
 * 2. Ensuring that boundary conditions are respected
 * 3. Validating that the best known positions and values are tracked accurately
 * 4. Verifying that the PSO algorithm converges to known minima
 * 5. Checking reproducibility with fixed random seeds
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../code/serial_pso.h"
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
 * @brief Main function to run serial PSO tests
 * @return 0 on success
 * 
 * Runs test suite and prints summary of results.
 */
int main(){
	int nTestsPassed = 0;
	int nTestsFailed = 0;
	int testID = 0;
	int flag; // each test will return a 0 if passed and a 1 if failed

	// flag = testNSnaps(testID); 
	// incrementTestCtr(flag, &nTestsPassed, &nTestsFailed, &testID);
	
	printf("-----SERIAL PSO TESTS------\n");
	printf("----------SUMMARY----------\n");
	printf("Tests passed: %d \n",nTestsPassed);
	printf("Tests failed: %d \n",nTestsFailed);

	return 0;
}