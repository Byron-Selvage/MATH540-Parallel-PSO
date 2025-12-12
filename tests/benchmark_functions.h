/**
 * @file test_functions.h
 * @brief Header file for benchmark test functions
 * 
 * Declares benchmark test functions to test PSO implementations.
 */
#ifndef BENCHMARK_FUNCTIONS_H
#define BENCHMARK_FUNCTIONS_H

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
float ackley(float* x, int dim);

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
float rastrigin(float* x, int dim);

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
float rosenbrock(float* x, int dim);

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
float sphere(float* x, int dim);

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
float styblinski_tang(float* x, int dim);

/**
 * @brief Get the bounds for a test function
 * @param func_name Name of the test function ("ackley", "rastrigin", "rosenbrock", "sphere", "styblinski_tang")
 * @param lower Pointer to store the lower bound (same for all dimensions)
 * @param upper Pointer to store the upper bound (same for all dimensions)
 * @return 0 on success, -1 if function name is not recognized
 * 
 */
int get_function_bounds(const char* func_name, float* lower, float* upper);

#endif