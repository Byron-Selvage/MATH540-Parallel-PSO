#!/bin/bash
#SBATCH -A math440_fall2025_eileenrmartin
#SBATCH -p student
#SBATCH --job-name=pso_test
#SBATCH --nodes=1 
#SBATCH --ntasks-per-node=4 
#SBATCH --cpus-per-task=1
#SBATCH --export=ALL 
#SBATCH --time=00:10:00
#SBATCH -o "results/test.out"
#SBATCH -e "results/test.err"

echo "Job ran on: $SLURM_NODELIST"

mkdir -p results

module purge
module load compilers/gcc/12.2.1
module load mpi/openmpi/gcc/4.1.6

make run_parallel_tests

make clean
