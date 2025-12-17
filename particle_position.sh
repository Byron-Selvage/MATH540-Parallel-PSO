#!/bin/bash
#SBATCH -A math440_fall2025_eileenrmartin
#SBATCH -p student
#SBATCH --job-name=pso_test
#SBATCH --nodes=1 
#SBATCH --ntasks-per-node=8 
#SBATCH --cpus-per-task=1
#SBATCH --export=ALL 
#SBATCH --time=00:20:00
#SBATCH -o "results/test.out"
#SBATCH -e "results/test.err"

echo "Job ran on: $SLURM_NODELIST"

mkdir -p results
mkdir -p writeup/particle_pos_data

module purge
module load compilers/gcc/12.2.1
module load mpi/openmpi/gcc/4.1.6

make build_serial
echo "Built serial version."
srun -n 1 ./build/test_serial output_positions 50
echo "Particle position serial output finished."

make clean


make build_parallel
echo "Built parallel version."
mpirun -n 8 ./build/test_parallel output_positions 50
echo "Particle position parallel output finished."

make clean
