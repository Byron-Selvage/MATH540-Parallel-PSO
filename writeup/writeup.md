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


## Question 2

We parallelize the Particle Swarm Optimization (PSO) algorithm using a distributed memory (MPI) model by dividing the swarm of particles among multiple processes, each with its own local memory. The main parallel algorithm is implemented in `parallel_optimize`.

**Initial Distribution:**  
Suppose we have $N$ particles and $P$ MPI processes. Each process $p$ ($0 \leq p < P$) is assigned $n_p$ particles, where $n_p = \lfloor N/P \rfloor$ for most processes, and the first $N \bmod P$ processes get one extra particle. Each process initializes its local particles independently, assigning random positions and velocities within the bounds of the problem (e.g., $[-5.12, 5.12]$ for the sphere function).

**Pseudocode for Distribution:**
```
For each process p in 0..P-1:
    Assign n_p particles to process p
    For each local particle i:
        Initialize position[i] randomly in bounds
        Initialize velocity[i] randomly
        Set personal best to initial position
```

**Parallel Iteration:**  
Each process maintains its own local copy of the current global best position and value. In each iteration:
1. Each process updates its local particles using the current global best position.
2. Each process finds its local best particle.
3. If a process finds a new local best that improves the global best, it broadcasts this information to all other processes using non-blocking MPI sends.
4. Each process checks for incoming updates from other processes and updates its global best if a better solution is received.

**Explicit Data Transferred:**  
Each broadcast sends $(d+1)$ floats: one for the value and $d$ for the position.

**Pseudocode for Main Loop:**
```
For iter = 1 to max_iters:
    For each local particle i:
        Update velocity and position using global_best_position
        Update personal best if improved
    Find local_best among local particles
    If local_best_value < global_best_value:
        global_best_value = local_best_value
        global_best_position = local_best_position
        Broadcast (global_best_value, global_best_position) to all processes
    Check for incoming (best_value, best_position) from other processes
    If received and best_value < global_best_value:
        global_best_value = best_value
        global_best_position = best_position
```

**Why Not Embarrassingly Parallel?**  
This algorithm is **not** embarrassingly parallel because each particle’s update depends on the current global best position, which may be found by any process. Processes must communicate improvements to the global best to all others, requiring frequent data exchange and synchronization of the best-known solution. Without this communication, each process would optimize independently and not benefit from discoveries made by other processes.

**Data Transferred:**  
Whenever a process finds a new global best, it sends the best value and position (a float and a float array of length $d$) to all other processes. Each process checks for and receives these updates asynchronously, ensuring all processes have the latest global best.

**Final Synchronization:**  
After all iterations, a final reduction and broadcast ensure all processes have the same best solution.

**Notation:**
- $N$: total number of particles
- $P$: number of MPI processes
- $n_p$: number of particles on process $p$
- $d$: dimension of the problem (e.g., $d=4$ for the sphere example)
- $\mathbf{x}_i$: position of particle $i$
- $\mathbf{v}_i$: velocity of particle $i$
- $\mathbf{g}$: current global best position
- $f(\mathbf{x})$: objective function (sphere: $f(\mathbf{x}) = \sum_{j=1}^d x_j^2$)

**Diagram:**

```
+-------------------+      +-------------------+      ...      +-------------------+
|   Process 0       |      |   Process 1       |               |   Process P-1     |
|-------------------|      |-------------------|               |-------------------|
| n_0 particles     |      | n_1 particles     |               | n_{P-1} particles |
| local best        |      | local best        |               | local best        |
| global best <---->|<---->| global best <---->|<---- ... <----| global best       |
+-------------------+      +-------------------+               +-------------------+
```

Each process updates its local particles, finds its local best, and communicates new global bests to all others.






