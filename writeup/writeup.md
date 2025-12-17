# Project 2 Writeup
Byron Selvage and Ryan Nguyen

Particle Swarm Optimization

## Question 1

The serial algorithm we are parallelizing is the Particle Swarm Optimization (PSO) algorithm, which is designed to find the minimum of a given function in a multi-dimensional space. The problem it addresses is global optimization, where the goal is to efficiently search for the best solution among many possible candidates, especially in cases where the search space is large or complex. In our implementation, each "particle" represents a candidate solution, and the swarm collectively explores the search space by updating each particle's position and velocity based on its own experience and the experience of the swarm.

The serial PSO algorithm proceeds as follows with the sphere as the example:  
1. Initialize each of the 1000 particles with a random position and velocity within the defined bounds of the problem (e.g., the sphere function).  
2. For each particle, evaluate the objective function at its current position and set this as its personal best.  
3. Identify the global best position among all particles.  
4. For a fixed number of iterations, repeat:  
   - For each particle, update its velocity based on its current velocity, the distance to its personal best, and the distance to the global best, using random coefficients.  
   - Update the particle's position using the new velocity, and clamp it within the allowed bounds.  
   - Evaluate the objective function at the new position, and update the personal and global bests if improvements are found.  
5. After all iterations, return the best position and value found.

For a problem size of 1000 particles and a function like the sphere function in $d$ dimensions, the number of operations per iteration is dominated by the updates and evaluations for each particle. Each iteration involves $O(1000 \times d)$ operations for updating positions, velocities, and evaluating the objective function. If the algorithm runs for $T$ iterations, the total number of operations is $O(1000 \times d \times T)$. For example, with 1000 particles, 30 dimensions, and 1000 iterations, the serial algorithm performs on the order of $30,000,000$ operations, not counting additional overhead for memory management and best-value tracking.

