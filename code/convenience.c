/**
 * @file convenience.c
 * @brief Implementation of convenience functions for PSO and tests
 */
#include "convenience.h"
#include <stdlib.h>
#include <math.h>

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
