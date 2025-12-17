#!/bin/bash
#SBATCH -A math440_fall2025_eileenrmartin
#SBATCH -p student
#SBATCH --job-name=pso_visualization
#SBATCH --nodes=1 
#SBATCH --ntasks-per-node=8 
#SBATCH --cpus-per-task=1
#SBATCH --export=ALL 
#SBATCH --time=00:10:00
#SBATCH -o "results/test.out"
#SBATCH -e "results/test.err"

echo "Job ran on: $SLURM_NODELIST"

# load python module
module load apps/python3

# activate conda environment required to run code
# note that you need to create this environment beforehand (with correct pacakages and name)
conda activate scientific_python

echo "Job has started!"
srun python code/ScriptsForVisualization/scaling_visualization.py
srun python code/ScriptsForVisualization/algorithm_visualization.py
echo "Job has finished!"
