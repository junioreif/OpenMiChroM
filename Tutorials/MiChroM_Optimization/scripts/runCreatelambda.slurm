#!/bin/bash -l

#SBATCH --job-name=opt
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --mem=8G
#SBATCH --export=ALL
#SBATCH --gres=gpu:1 
#SBATCH --time=10:00:00


# runOpt needs args --> $1: iteraction step  $2: input folder $3:sequence file
# $4: normalized probability .npy target $5: replica output folders

# These cluster scripts use the full 1,356-bin sequence, not the notebook sample.
probability_target=../iteration_0/contact_probability.npy
if [[ ! -f "$probability_target" ]]; then
    echo "Run Tutorial_MiChroM_Optimization.ipynb with FULL_CHROMOSOME=True through target normalization first." >&2
    exit 1
fi
# runIteraction.slurm samples lambda_0; fit its first update into lambda_1.
python runOpt.py 0 ../input/ ../input/seq_chr10_100k.txt "$probability_target" output_*

