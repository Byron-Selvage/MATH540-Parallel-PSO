#!/bin/bash
#SBATCH -A math440_fall2025_eileenrmartin
#SBATCH -p student
#SBATCH --job-name=pso_strong_scaling
#SBATCH --nodes=1 
#SBATCH --ntasks-per-node=32 
#SBATCH --cpus-per-task=1
#SBATCH --export=ALL 
#SBATCH --time=00:10:00
#SBATCH -o "results/test.out"
#SBATCH -e "results/test.err"

# For strong scaling tests
echo "Job ran on: $SLURM_NODELIST"

mkdir -p results

module purge
module load compilers/gcc/12.2.1
module load mpi/openmpi/gcc/4.1.6

make build_parallel

# Call for timing tests, set to 1000 particles
for np in 1 2 4 8 16 32; do
    mpirun -np $np ./build/test_parallel timing 1000
done

echo "Strong scaling tests finished."

make clean
