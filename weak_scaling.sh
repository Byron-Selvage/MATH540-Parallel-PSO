#!/bin/bash
#SBATCH -A math440_fall2025_eileenrmartin
#SBATCH -p student
#SBATCH --job-name=pso_test
#SBATCH --nodes=1 
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --export=ALL 
#SBATCH --time=00:10:00
#SBATCH -o "results/test.out"
#SBATCH -e "results/test.err"

# For weak scaling tests
echo "Job ran on: $SLURM_NODELIST"

mkdir -p results

module purge
module load compilers/gcc/12.2.1
module load mpi/openmpi/gcc/4.1.6

make build_parallel

# Weak scaling: increase particles per core
for particles_per_core in 100 200 400 800 1600; do
    total_particles=$((particles_per_core * 8))
    mpirun -np 8 ./build/test_parallel timing $total_particles
done

echo "Weak scaling tests finished."

make clean
