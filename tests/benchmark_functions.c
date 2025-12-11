/**
 * @file test_functions.c
 * @brief Implementation of benchmark test functions
 */
#define _USE_MATH_DEFINES
#include <math.h>
#include <string.h>
#include "benchmark_functions.h"

/**
 * @brief Ackley test function
 * @param x Pointer to the input array
 * @param dim Dimension of the input array
 * @return Function value at x
 * 
 * The Ackley function has global minimum at f(0,...,0) = 0
 * 
 * @see https://www.sfu.ca/~ssurjano/ackley.html
 */
float ackley(float* x, int dim) {
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    
    for (int i = 0; i < dim; i++) {
        sum1 += x[i] * x[i];
        sum2 += cosf(2.0f * M_PI * x[i]);
    }
    
    float term1 = -20.0f * expf(-0.2f * sqrtf(sum1 / dim));
    float term2 = -expf(sum2 / dim);
    
    return term1 + term2 + 20.0f + expf(1.0f);
}

/**
 * @brief Rastrigin test function
 * @param x Pointer to the input array
 * @param dim Dimension of the input array
 * @return Function value at x
 * 
 * The Rastrigin function has global minimum at f(0,...,0) = 0
 * 
 * @see https://www.sfu.ca/~ssurjano/rastr.html
 */
float rastrigin(float* x, int dim) {
    float sum = 10.0f * dim;
    
    for (int i = 0; i < dim; i++) {
        sum += x[i] * x[i] - 10.0f * cosf(2.0f * M_PI * x[i]);
    }
    
    return sum;
}

/**
 * @brief Rosenbrock test function
 * @param x Pointer to the input array
 * @param dim Dimension of the input array
 * @return Function value at x
 * 
 * The Rosenbrock function has global minimum at f(1,...,1) = 0
 * 
 * @see https://www.sfu.ca/~ssurjano/rosen.html
 */
float rosenbrock(float* x, int dim) {
    float sum = 0.0f;
    
    for (int i = 0; i < dim - 1; i++) {
        float term1 = x[i + 1] - x[i] * x[i];
        float term2 = 1.0f - x[i];
        sum += 100.0f * term1 * term1 + term2 * term2;
    }
    
    return sum;
}

/**
 * @brief Sphere test function
 * @param x Pointer to the input array
 * @param dim Dimension of the input array
 * @return Function value at x
 * 
 * The Sphere function has global minimum at f(0,...,0) = 0
 * 
 * @see https://www.sfu.ca/~ssurjano/spheref.html
 */
float sphere(float* x, int dim) {
    float sum = 0.0f;
    
    for (int i = 0; i < dim; i++) {
        sum += x[i] * x[i];
    }
    
    return sum;
}

/**
 * @brief Styblinski-Tang test function
 * @param x Pointer to the input array
 * @param dim Dimension of the input array
 * @return Function value at x
 * 
 * The Styblinski-Tang function has global minimum at f(-2.903534,...,-2.903534) = -39.16599 * dim
 * 
 * @see https://www.sfu.ca/~ssurjano/stybtang.html
 */
float styblinski_tang(float* x, int dim) {
    float sum = 0.0f;
    
    for (int i = 0; i < dim; i++) {
        float xi = x[i];
        sum += xi * xi * xi * xi - 16.0f * xi * xi + 5.0f * xi;
    }
    
    return sum / 2.0f;
}

/**
 * @brief Get the bounds for a test function
 * @param func_name Name of the test function ("ackley", "rastrigin", "rosenbrock", "sphere", "styblinski_tang")
 * @param lower Pointer to store the lower bound (same for all dimensions)
 * @param upper Pointer to store the upper bound (same for all dimensions)
 * @return 0 on success, -1 if function name is not recognized
 * 
 */
int get_function_bounds(const char* func_name, float* lower, float* upper) {
    if (strcmp(func_name, "Ackley") == 0) {
        *lower = -32.768f;
        *upper = 32.768f;
    } else if (strcmp(func_name, "Rastrigin") == 0) {
        *lower = -5.12f;
        *upper = 5.12f;
    } else if (strcmp(func_name, "Rosenbrock") == 0) {
        *lower = -5.0f;
        *upper = 10.0f;
    } else if (strcmp(func_name, "Sphere") == 0) {
        *lower = -5.12f;
        *upper = 5.12f;
    } else if (strcmp(func_name, "Styblinski-Tang") == 0) {
        *lower = -5.0f;
        *upper = 5.0f;
    } else {
        return -1;
    }
    return 0;
}
